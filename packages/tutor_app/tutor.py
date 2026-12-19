#!/usr/bin/env python3
__version__ = "0.5.7"

import json
import fcntl
import math
import re
import threading
import requests
from pathlib import Path
from datetime import datetime, timedelta


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]  # packages/tutor_app -> repo root
PKG_DIR = Path(__file__).resolve().parent  # prompts/catalogs

SYSTEM_PROMPT_FILE = PKG_DIR / "system_prompt.md"
STATE_FILE = BASE_DIR / "learner_state.json"  # legacy default path
DEFAULT_USER_ID = "george"
# When True (gateway sets this), save_state/load_state never fall back to
# DEFAULT_USER_ID silently — prevents writing user A's state into george's file.
STRICT_USERS = False

# Per-user reentrant lock: load → LLM turn → save (CLI + web, same user)
_USER_LOCKS: dict[str, threading.RLock] = {}
_USER_LOCKS_MU = threading.Lock()


def acquire_user_lock(user_id: str | None = None) -> threading.RLock:
    """Return an RLock for this user (create on first use)."""
    uid = (user_id or DEFAULT_USER_ID).strip().lower() or DEFAULT_USER_ID
    with _USER_LOCKS_MU:
        lock = _USER_LOCKS.get(uid)
        if lock is None:
            lock = threading.RLock()
            _USER_LOCKS[uid] = lock
        return lock


def resolve_state_path(user_id: str | None = None) -> Path:
    """Always use data/users/<id>/learner_state.json — never share one file across users.

    Legacy root learner_state.json is only *copied once* into the user dir when:
    - per-user file is missing, AND
    - legacy exists, AND
    - legacy learner.id matches this user (or is empty and user is DEFAULT_USER_ID).
    After that every load/save is per-user only.
    """
    uid = (user_id or DEFAULT_USER_ID).strip().lower() or DEFAULT_USER_ID
    try:
        import auth
        path = auth.state_path(uid)
    except Exception:
        path = BASE_DIR / "data" / "users" / uid / "learner_state.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    if path.exists():
        return path

    # One-time adopt legacy root file if it belongs to this user
    if STATE_FILE.exists():
        try:
            raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            lid = str((raw.get("learner") or {}).get("id") or "").strip().lower()
            belongs = (lid == uid) or (not lid and uid == DEFAULT_USER_ID)
            # Never adopt another user's state (e.g. vriend1 → george)
            if belongs and not path.exists():
                import shutil
                shutil.copy2(STATE_FILE, path)
        except Exception:
            pass
    return path

CATALOG_FILE = PKG_DIR / "misconception_catalog.json"
METRICS_DIR = BASE_DIR / "metrics"

# Native Ollama chat API — honors think:false more reliably than /v1 for Qwen3.8
OLLAMA_HOST = "http://localhost:11434"
MODEL_URL = f"{OLLAMA_HOST}/api/chat"

# Exact name from: ollama list
MODEL_NAME = "qwen3.8:27b"  # change to gemma4:e4b / qwen2.5:14b as needed

TEMPERATURE = 0.4
REQUEST_TIMEOUT = 900

# Thinking control for this tutor only (per request).
# For qwen3.8:27b supported values are typically: false, "low", "medium", "xhigh"
# false / "none" = no chain-of-thought (fastest)
THINK = False  # set to "low" if you want a little reasoning without full depth

# Stream tokens from Ollama and live-print the learner-facing "response" field.
# Structured JSON is still collected in full for routing/assessment.
STREAM = True

# Maximum amount of conversation kept in the active context.
# This prevents the prompt from growing forever.
MAX_CONVERSATION_MESSAGES = 6  # shorter window → less self-copy of prior tutor turns

# Session target. The tutor may continue longer if useful.
DEFAULT_SESSION_MINUTES = 30

# --- State hygiene (disk growth without losing mastery signal) ---
MAX_HISTORY_ENTRIES = 40          # session breadcrumbs only
MAX_EVIDENCE_PER_CONCEPT = 8      # recent evidence windows
MAX_MISCONCEPTIONS_PER_CONCEPT = 8

def _load_concept_parent_defaults() -> dict:
    """Subject-specific parent links live in taxonomy_defaults.json (data, not code)."""
    path = PKG_DIR / "taxonomy_defaults.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


CONCEPT_PARENT_DEFAULTS = _load_concept_parent_defaults()


MAX_OUTPUT_TOKENS = 1400          # phase A: response + routing + assessment + gap_card + session


# --- LLM client (see llm.py) ---
from llm import (  # noqa: E402
    MODEL_URL,
    MODEL_NAME,
    TEMPERATURE,
    REQUEST_TIMEOUT,
    THINK,
    STREAM,
    MAX_OUTPUT_TOKENS,
    OLLAMA_HOST,
    extract_json_object,
    extract_partial_response_field,
    extract_partial_routing_action,
    ask_model,
    ask_model_with_json_retry,
    JSON_REMINDER,
)

from policy import suggest_next_activity  # noqa: E402


# ============================================================
# TERMINAL UI
# ============================================================

USE_COLOR = True

RESET = "\033[0m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
GRAY = "\033[90m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"


def c(text, colour):
    if not USE_COLOR:
        return text
    return f"{colour}{text}{RESET}"


def divider():
    print(
        c(
            "────────────────────────────────────────────────────────────",
            GRAY
        )
    )


def show_you_prompt():
    divider()
    print(c("YOU", BOLD + CYAN))
    divider()


def show_tutor(answer, already_streamed=False):
    """
    Print the learner-facing tutor message.
    If already_streamed=True, only print a trailing blank line (body was live).
    """
    if already_streamed:
        print()
        return
    divider()
    print(c("TUTOR", BOLD + GREEN))
    divider()
    print()
    print((answer or "").strip())
    print()


def show_status(text):
    print(c(f"[{text}]", GRAY))


# ============================================================
# DEFAULT STATE
# ============================================================

def default_state():
    return {
        "version": 3,

        "learner": {
            "id": "george",
            "preferences": {
                "language": "nl",
                "tutor_style": "socratic",
                "session_length_minutes": DEFAULT_SESSION_MINUTES
            }
        },

        "active_session": {
            "active": False,
            "subject_id": None,
            "started_at": None,
            "last_activity": None,
            "question_number": 0,
            "hint_count": 0,
            "current_concept_id": None,
            "current_activity": None,
            "resume_instruction": None,
            "pending_goal": False,
            "just_resumed": False,
            # Working memory for continuity (not full history)
            "session_thread": None,      # 2–4 sentences: established / open
            "last_tutor_question": None,  # anti-repeat
            "recent_questions": [],       # last few questions (max 5)
        },

        "subjects": {},

        # Taxonomy + auto-curation (learner never sees this)
        "meta": {
            "pending_catalog": [],   # MC promotion candidates
            "taxonomy_events": [],   # link/merge proposals log (last N)
        },

        "review_queue": [],

        "history": []
    }


# ============================================================
# FILE / STATE MANAGEMENT
# ============================================================

def atomic_save_json(path, data):
    """
    Write JSON safely using a temporary file and atomic replace.
    """

    tmp = path.with_suffix(path.suffix + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )
        f.write("\n")

    tmp.replace(path)


def prune_learner_state(state):
    """Keep mastery signal; drop bulk that does not help teaching.

    - history: last MAX_HISTORY_ENTRIES only
    - evidence: last MAX_EVIDENCE_PER_CONCEPT per concept
    - misconceptions: prefer open/improving; drop oldest resolved beyond cap
    - active_session.open_threads: drop closed threads older than the last 3 open/scaffolded
    - stale open MCs (>30 days, medium, no remediation activity) → improving (hygiene)
    Does NOT delete subjects, concepts, dimension scores, or FSRS fields.
    """
    if not isinstance(state, dict):
        return state
    hist = state.get("history")
    if isinstance(hist, list) and len(hist) > MAX_HISTORY_ENTRIES:
        state["history"] = hist[-MAX_HISTORY_ENTRIES:]

    # Compact open_threads: keep open/scaffolded + last few closed
    active = state.get("active_session")
    if isinstance(active, dict):
        threads = active.get("open_threads")
        if isinstance(threads, list) and len(threads) > 6:
            opens = [t for t in threads if isinstance(t, dict) and t.get("status") in ("open", "scaffolded", "hinted")]
            closed = [t for t in threads if isinstance(t, dict) and t.get("status") == "closed"]
            active["open_threads"] = (opens + closed)[-6:]

    now = datetime.now()
    for sub in (state.get("subjects") or {}).values():
        if not isinstance(sub, dict):
            continue
        for concept in (sub.get("concepts") or {}).values():
            if not isinstance(concept, dict):
                continue
            ev = concept.get("evidence")
            if isinstance(ev, list) and len(ev) > MAX_EVIDENCE_PER_CONCEPT:
                concept["evidence"] = ev[-MAX_EVIDENCE_PER_CONCEPT:]
            mcs = concept.get("misconceptions")
            if not isinstance(mcs, list):
                continue
            # Hygiene: very old open medium MCs without id → mark improving (stop force loops)
            for m in mcs:
                if not isinstance(m, dict):
                    continue
                if m.get("status", "open") != "open":
                    continue
                if str(m.get("severity", "")).lower() == "high":
                    continue  # high stays until explicitly resolved
                created = m.get("created_at")
                if not created:
                    continue
                try:
                    dt = datetime.fromisoformat(str(created).replace("Z", ""))
                    age_days = (now - dt).days
                except Exception:
                    continue
                if age_days >= 30:
                    m["status"] = "improving"
                    m["resolved_hint"] = m.get("resolved_hint") or "auto: stale open MC (>30d)"
            if len(mcs) <= MAX_MISCONCEPTIONS_PER_CONCEPT:
                continue
            openish = [m for m in mcs if isinstance(m, dict) and m.get("status", "open") != "resolved"]
            resolved = [m for m in mcs if isinstance(m, dict) and m.get("status") == "resolved"]
            strings = [m for m in mcs if not isinstance(m, dict)]
            kept = openish + strings
            room = MAX_MISCONCEPTIONS_PER_CONCEPT - len(kept)
            if room > 0:
                kept.extend(resolved[-room:])
            else:
                kept = kept[-MAX_MISCONCEPTIONS_PER_CONCEPT:]
            concept["misconceptions"] = kept
    return state



def clamp_fsrs_fields(state):
    """Prevent runaway FSRS stability from noisy grades / /state turns."""
    for sub in (state.get("subjects") or {}).values():
        if not isinstance(sub, dict):
            continue
        for c in (sub.get("concepts") or {}).values():
            if not isinstance(c, dict):
                continue
            st = c.get("stability")
            if isinstance(st, (int, float)) and st > 3650:  # ~10 years max
                c["stability"] = 3650.0
            diff = c.get("difficulty")
            if isinstance(diff, (int, float)):
                c["difficulty"] = max(1.0, min(10.0, float(diff)))
    return state


def _state_lock_path(path: Path | None = None):
    p = path or STATE_FILE
    return Path(str(p) + ".lock")


def _resolve_uid(state, user_id: str | None = None) -> str:
    """Pick which user's file to read/write.

    Priority:
      1. explicit user_id argument
      2. state['learner']['id']  (the blob knows who it belongs to)
      3. DEFAULT_USER_ID only if STRICT_USERS is False (CLI convenience)

    Never map a missing user_id to a *real other person* when the state
    already carries learner.id — that was the multi-user contamination bug
    (start_session/close_session called save_state(state) without user_id,
    which used to write vriend1's blob into data/users/george/).
    """
    if user_id:
        return str(user_id).strip().lower() or DEFAULT_USER_ID
    try:
        lid = str((state.get("learner") or {}).get("id") or "").strip().lower()
    except Exception:
        lid = ""
    if lid:
        return lid
    if STRICT_USERS:
        raise RuntimeError(
            "save_state/load without user_id and state has no learner.id "
            "(STRICT_USERS=True — refusing DEFAULT_USER_ID fallback)"
        )
    return DEFAULT_USER_ID


import contextvars as _contextvars
_PERSIST = _contextvars.ContextVar("tutor_persist", default=True)


def set_persistence(on):
    """core.handle_turn(save=False) switches ALL state writes off for the duration of the turn (every path, incl. quiet
    switches / session starts). A ContextVar, not a global: another request thread keeps writing normally."""
    return _PERSIST.set(bool(on))


def reset_persistence(token):
    _PERSIST.reset(token)


def save_state(state, user_id: str | None = None):
    """Persist learner state with an exclusive file lock (CLI + web safe).

    user_id selects data/users/<id>/learner_state.json (multi-user web).
    If omitted, uses state['learner']['id'] (never silently DEFAULT_USER_ID
    when the blob already belongs to someone else).
    """
    if not _PERSIST.get():
        return
    try:
        hygiene_misconceptions(state)
    except Exception:
        pass
    try:
        clamp_fsrs_fields(state)
    except Exception:
        pass
    try:
        ensure_concept_tree(state)
    except Exception:
        pass
    prune_learner_state(state)

    uid = _resolve_uid(state, user_id)
    path = resolve_state_path(uid)
    try:
        lid = str((state.get("learner") or {}).get("id") or "").strip().lower()
    except Exception:
        lid = ""
    if lid and lid != uid:
        # Never write user A's state blob into user B's file
        raise RuntimeError(
            f"CROSS-USER SAVE BLOCKED: state.learner.id={lid!r} but path user={uid!r} ({path})"
        )
    try:
        state.setdefault("learner", {})["id"] = uid
    except Exception:
        pass
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    lock_path = _state_lock_path(path)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    try:
        with open(lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                atomic_save_json(path, state)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except Exception:
        atomic_save_json(path, state)


def migrate_state(old):
    """
    Convert older learner_state formats into v2 where possible.
    """

    new = default_state()

    if not isinstance(old, dict):
        return new

    # Learner
    if isinstance(old.get("learner"), dict):
        new["learner"].update(old["learner"])

        old_preferences = old["learner"].get("preferences")

        if isinstance(old_preferences, dict):
            new["learner"]["preferences"].update(
                old_preferences
            )

    # Already v2
    if "subjects" in old:
        if isinstance(old["subjects"], dict):
            new["subjects"] = old["subjects"]

    # Old v1 concepts
    elif isinstance(old.get("concepts"), dict):

        if old["concepts"]:

            new["subjects"]["general"] = {
                "title": "General",
                "created_at": datetime.now().isoformat(),
                "concepts": {}
            }

            for name, value in old["concepts"].items():

                if not isinstance(value, dict):
                    value = {}

                new["subjects"]["general"]["concepts"][name] = {
                    "knowledge": value.get(
                        "knowledge",
                        value.get("status", 0.0)
                    ),
                    "retrieval": value.get(
                        "retrieval",
                        0.0
                    ),
                    "application": value.get(
                        "application",
                        0.0
                    ),
                    "explanation": value.get(
                        "explanation",
                        0.0
                    ),
                    "transfer": value.get(
                        "transfer",
                        0.0
                    ),
                    "misconceptions": value.get(
                        "misconceptions",
                        []
                    ),
                    "evidence": value.get(
                        "evidence",
                        []
                    ),
                    "last_practiced": value.get(
                        "last_practiced"
                    ),
                    "next_review": value.get(
                        "next_review"
                    )
                }

    # Active session
    if isinstance(old.get("active_session"), dict):
        new["active_session"].update(
            old["active_session"]
        )

    # Old session format
    elif isinstance(old.get("session"), dict):
        old_session = old["session"]

        for key in [
            "question_number",
            "questions_asked"
        ]:
            if key in old_session:
                new["active_session"]["question_number"] = (
                    old_session[key]
                )

        if "current_concept" in old_session:
            new["active_session"]["current_concept_id"] = (
                old_session["current_concept"]
            )

    # History
    if isinstance(old.get("history"), list):
        new["history"] = old["history"]

    # Review queue
    if isinstance(old.get("review_queue"), list):
        new["review_queue"] = old["review_queue"]

    # Meta (v3)
    if isinstance(old.get("meta"), dict):
        new.setdefault("meta", {})
        new["meta"].update({
            k: v for k, v in old["meta"].items()
            if k in ("pending_catalog", "taxonomy_events")
        })
        if not isinstance(new["meta"].get("pending_catalog"), list):
            new["meta"]["pending_catalog"] = []
        if not isinstance(new["meta"].get("taxonomy_events"), list):
            new["meta"]["taxonomy_events"] = []
    else:
        new["meta"] = {
            "pending_catalog": [],
            "taxonomy_events": [],
        }

    new["version"] = 3
    normalize_taxonomy_fields(new)
    return new


def normalize_taxonomy_fields(state):
    """
    Ensure every subject/concept has hierarchy + alias fields (v3).
    Safe to call repeatedly. Does not change learning scores.
    """
    state.setdefault("meta", {
        "pending_catalog": [],
        "taxonomy_events": [],
    })
    state["meta"].setdefault("pending_catalog", [])
    state["meta"].setdefault("taxonomy_events", [])

    for sid, sub in (state.get("subjects") or {}).items():
        if not isinstance(sub, dict):
            continue
        sub.setdefault("parent_id", None)
        sub.setdefault("related", [])
        sub.setdefault("aliases", [])
        if not isinstance(sub["related"], list):
            sub["related"] = []
        if not isinstance(sub["aliases"], list):
            sub["aliases"] = []
        # Drop invalid parent (self or missing)
        pid = sub.get("parent_id")
        if pid == sid or (pid and pid not in state["subjects"]):
            sub["parent_id"] = None
        for cid, concept in (sub.get("concepts") or {}).items():
            if not isinstance(concept, dict):
                continue
            concept.setdefault("parent_concept_id", None)
            concept.setdefault("aliases", [])
            concept.setdefault("prerequisites", [])
            if not isinstance(concept["aliases"], list):
                concept["aliases"] = []
            if not isinstance(concept["prerequisites"], list):
                concept["prerequisites"] = []
            pc = concept.get("parent_concept_id")
            if pc == cid or (pc and pc not in sub.get("concepts", {})):
                concept["parent_concept_id"] = None


def _migrate_diagnostic_flags(state: dict) -> None:
    """Mark subjects that already have concepts as diagnostic-done (no re-intake)."""
    for _sid, _sub in (state.get("subjects") or {}).items():
        if not isinstance(_sub, dict):
            continue
        d = _sub.get("diagnostic")
        if isinstance(d, dict) and d.get("status") == "done":
            continue
        concepts = _sub.get("concepts") or {}
        if concepts:
            _sub["diagnostic"] = {
                "status": "done",
                "turns": int((d or {}).get("turns") or 0) if isinstance(d, dict) else 0,
                "max_turns": 3,
                "level_estimate": (
                    (d or {}).get("level_estimate") if isinstance(d, dict) else None
                ) or "emerging",
                "notes": (
                    ((d or {}).get("notes") if isinstance(d, dict) else None)
                    or "migrated: existing subject"
                )[:400],
            }


def load_state(user_id: str | None = None):
    """Load learner state for user_id (multi-user) or default/legacy path."""
    path = resolve_state_path(user_id)
    if not path.exists():
        state = default_state()
        try:
            state.setdefault("learner", {})["id"] = (user_id or DEFAULT_USER_ID)
        except Exception:
            pass
        save_state(state, user_id=user_id)
        return state

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        backup = path.with_suffix(
            path.suffix + f".bak-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        )
        try:
            path.rename(backup)
        except Exception:
            pass
        state = default_state()
        try:
            state.setdefault("learner", {})["id"] = (user_id or DEFAULT_USER_ID)
        except Exception:
            pass
        save_state(state, user_id=user_id)
        return state

    if isinstance(raw, dict) and int(raw.get("version") or 0) >= 2:
        state = raw
    else:
        state = migrate_state(raw)

    # HARD GUARD: never treat another user's file as this user.
    # (Silent overwrite of learner.id previously masked cross-user contamination.)
    uid = (user_id or DEFAULT_USER_ID).strip().lower() or DEFAULT_USER_ID
    try:
        lid = str((state.get("learner") or {}).get("id") or "").strip().lower()
    except Exception:
        lid = ""
    if lid and lid != uid:
        # Quarantine mismatched file so we stop serving wrong data
        bad = path.with_suffix(
            path.suffix + f".MISMATCH-{lid}-as-{uid}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        )
        try:
            path.rename(bad)
        except Exception:
            try:
                import shutil
                shutil.copy2(path, bad)
            except Exception:
                pass
        # Prefer known-good backup: must match learner.id, pick largest subject count
        restored = None
        best_score = -1
        best_bak = None
        best_cand = None
        for bak in path.parent.glob("learner_state.json.bak*"):
            try:
                cand = json.loads(bak.read_text(encoding="utf-8"))
                cid = str((cand.get("learner") or {}).get("id") or "").strip().lower()
                if cid and cid != uid:
                    continue  # never restore another user's state
                nsub = len(cand.get("subjects") or {})
                score = nsub
                if "ai_agents" in (cand.get("subjects") or {}) and uid == "george":
                    score += 100
                if score > best_score:
                    best_score = score
                    best_bak = bak
                    best_cand = cand
            except Exception:
                continue
        if best_cand is not None and best_bak is not None:
            import shutil
            shutil.copy2(best_bak, path)
            restored = best_cand
            restored.setdefault("learner", {})["id"] = uid
        if restored is None:
            state = default_state()
            state.setdefault("learner", {})["id"] = uid
            save_state(state, user_id=uid)
            return state
        state = restored
        # fall through to normalize

    try:
        state.setdefault("learner", {})["id"] = uid
    except Exception:
        pass
    normalize_taxonomy_fields(state)
    _migrate_diagnostic_flags(state)
    return state


# ============================================================
# SYSTEM PROMPT
# ============================================================

def load_system_prompt():

    if not SYSTEM_PROMPT_FILE.exists():
        return """
You are a Socratic learning tutor.
Teach through questions, retrieval, application and guided discovery.
Do not give the answer immediately when the learner can discover it.
"""

    return SYSTEM_PROMPT_FILE.read_text(
        encoding="utf-8"
    )


# ============================================================
# SUBJECT / CONCEPT HELPERS
# ============================================================

INVALID_IDS = {
    "", "none", "null", "unknown", "n/a", "na", "undefined",
    "n_a", "not_applicable", "geen", "onbekend"
}


def normalize_id(text):
    """Normalize text to a safe identifier. Returns empty string if invalid."""
    if text is None:
        return ""

    text = str(text).strip().lower()

    text = re.sub(
        r"[^a-z0-9à-ÿ]+",
        "_",
        text
    )

    text = text.strip("_")[:80]

    if text in INVALID_IDS:
        return ""

    return text


def is_valid_id(value):
    """Return True only if the value is a usable subject/concept id."""
    normalized = normalize_id(value)
    return bool(normalized) and normalized not in INVALID_IDS


def resolve_subject_id(state, subject_id, title=None):
    """
    Map id/title/alias to an existing subject_id when possible.
    Prevents duplicate subjects for the same topic (aliases / near titles).
    """
    sid = normalize_id(subject_id)
    subjects = state.get("subjects") or {}
    if sid and sid in subjects:
        return sid

    # Match by alias or title
    candidates = []
    if title:
        candidates.append(str(title).strip().lower())
    if sid:
        candidates.append(sid.replace("_", " "))
        candidates.append(sid)

    for existing_id, sub in subjects.items():
        if not isinstance(sub, dict):
            continue
        title_l = str(sub.get("title") or "").strip().lower()
        aliases = [str(a).strip().lower() for a in (sub.get("aliases") or [])]
        alias_ids = [normalize_id(a) for a in (sub.get("aliases") or [])]
        for c in candidates:
            if not c:
                continue
            c_norm = normalize_id(c)
            if c == title_l or c in aliases:
                return existing_id
            if c_norm and (c_norm == existing_id or c_norm in alias_ids):
                return existing_id
    return sid or ""



def rename_subject_title(state, subject_id: str, new_title: str) -> str | None:
    """Update display title for an existing subject. Keeps id stable; old title → alias."""
    sid = normalize_id(subject_id) if subject_id else None
    if not sid or sid not in state.get("subjects", {}):
        return None
    title = short_subject_title(str(new_title or "").strip())
    if not title or title == "general":
        return None
    sub = state["subjects"][sid]
    old = str(sub.get("title") or "").strip()
    sub["title"] = title
    sub["updated_at"] = datetime.now().isoformat()
    aliases = list(sub.get("aliases") or [])
    if old and old.lower() != title.lower() and old not in aliases:
        aliases.append(old)
    # also keep short forms
    if title not in aliases:
        pass
    sub["aliases"] = aliases[-12:]
    return title


def parse_subject_rename(text: str) -> str | None:
    """If the learner is mainly renaming the *active* subject, return the new title."""
    pair = parse_subject_rename_pair(text)
    if pair and pair[1] and not pair[0]:
        return pair[1]
    if pair and pair[1] and pair[0]:
        return pair[1]
    return None


def parse_subject_rename_pair(text: str) -> tuple[str | None, str | None] | None:
    """Return (old_title_or_None, new_title) for rename intents, else None.

    Supports:
      /rename EMS
      /rename EMS Eco Wet -> EMS
      /rename EMS Eco Wet | EMS
      het onderwerp is EMS
      hernoem EMS Eco Wet naar EMS
      naam van EMS Eco Wet wijzigen naar EMS
    """
    raw = (text or "").strip()
    if not raw:
        return None
    low = raw.lower().strip()

    if low.startswith("/rename"):
        rest = raw[7:].strip().lstrip(":").strip()
        if not rest:
            return None
        for sep in ("->", "→", "|", " naar ", " to "):
            if sep in rest:
                a, b = rest.split(sep, 1)
                old_t = a.strip().strip(chr(34) + chr(39))
                new_t = short_subject_title(b.strip().strip(chr(34) + chr(39)))
                if new_t and new_t != "general":
                    return (old_t or None, new_t)
        return (None, short_subject_title(rest))

    patterns_pair = [
        r"(?i)^(?:de\s+)?naam\s+van\s+(?:het\s+)?onderwerp\s+(.+?)\s+(?:wijzigen|veranderen|aanpassen)\s+naar\s+(.+)$",
        r"(?i)^(?:de\s+)?naam\s+van\s+(.+?)\s+(?:wijzigen|veranderen|aanpassen)\s+naar\s+(.+)$",
        r"(?i)^(?:hernoem|hernoemen|noem)\s+(.+?)\s+naar\s+(.+)$",
        r"(?i)^rename\s+(.+?)\s+to\s+(.+)$",
        r"(?i)^(?:ik\s+wil\s+)?(?:de\s+)?naam\s+van\s+(.+?)\s+(?:onderwerp\s+)?(?:wijzigen|veranderen)\s+naar\s+(.+)$",
    ]
    for pat in patterns_pair:
        m = re.match(pat, raw.strip())
        if m:
            old_t = m.group(1).strip().strip(chr(34) + chr(39))
            new_t = short_subject_title(m.group(2).strip().strip(chr(34) + chr(39)))
            if new_t and new_t != "general":
                return (old_t, new_t)

    patterns = [
        r"(?i)^(?:het\s+)?onderwerp\s+is\s+[:\s]*(.+)$",
        r"(?i)^(?:noem|noemen|hernoem|hernoemen)\s+(?:het\s+)?(?:onderwerp\s+)?(?:naar\s+|als\s+)?(.+)$",
        r"(?i)^(?:titel|title)\s*[:=]\s*(.+)$",
        r"(?i)^(?:liever|liever noemen)\s+(.+)$",
        r"(?i)^(?:call it|name it|rename (?:it|to)|title)\s*[:=]?\s*(.+)$",
    ]
    for pat in patterns:
        m = re.match(pat, raw.strip())
        if m:
            cand = short_subject_title(m.group(1).strip().strip(chr(34) + chr(39)))
            if cand and cand != "general" and len(cand) <= 60:
                return (None, cand)
    return None


def resolve_subject_for_rename(state, hint: str | None) -> str | None:
    """Find subject id by title/id/alias hint."""
    if not hint:
        return None
    hint = str(hint).strip()
    if not hint:
        return None
    # exact id
    nid = normalize_id(hint)
    if nid in state.get("subjects", {}):
        return nid
    resolved = resolve_subject_id(state, hint, title=hint)
    if resolved and resolved in state.get("subjects", {}):
        return resolved
    matches = find_matching_subjects(state, hint)
    if matches and matches[0][1] >= 40:
        return matches[0][0]
    # case-insensitive title equality
    hlow = hint.lower()
    for sid, sub in (state.get("subjects") or {}).items():
        if str(sub.get("title") or "").lower() == hlow:
            return sid
        for al in sub.get("aliases") or []:
            if str(al).lower() == hlow:
                return sid
    return None


def ensure_subject(state, subject_id, title=None, parent_id=None):
    """
    Ensure a subject exists. Never create subjects from invalid or empty IDs.
    Resolves aliases to existing subjects to limit wildgroei.
    Returns the final subject_id (or 'general' as last resort).
    """
    resolved = resolve_subject_id(state, subject_id, title=title)
    subject_id = resolved if resolved else normalize_id(subject_id)

    if not subject_id:
        subject_id = "general"

    if subject_id not in state["subjects"]:
        clean_title = title
        if clean_title:
            clean_title = short_subject_title(str(clean_title).strip())
            if clean_title == "general" and subject_id:
                clean_title = subject_id.replace("_", " ").title()
        else:
            clean_title = subject_id.replace("_", " ").title()
        # Prefer short id derived from title when the proposed id is a long sentence
        if subject_id.count("_") >= 5 or len(subject_id) > 40:
            better = normalize_id(clean_title)
            if better and better not in state["subjects"]:
                subject_id = better

        state["subjects"][subject_id] = {
            "title": clean_title,
            "goal": None,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "parent_id": None,
            "related": [],
            "aliases": [],
            "concepts": {}
        }

    sub = state["subjects"][subject_id]
    sub.setdefault("parent_id", None)
    sub.setdefault("related", [])
    sub.setdefault("aliases", [])

    # Optional parent link (must exist, no cycles)
    if parent_id:
        pid = normalize_id(parent_id)
        if pid and pid in state["subjects"] and pid != subject_id:
            # prevent trivial cycle parent→child→parent
            if state["subjects"][pid].get("parent_id") != subject_id:
                sub["parent_id"] = pid

    # If title looks like an alternate name, keep as alias
    if title:
        t = str(title).strip()
        if t and t.lower() != str(sub.get("title") or "").lower():
            if len(t) <= 60 and t.count(" ") <= 6:
                aliases = sub.setdefault("aliases", [])
                if t not in aliases and normalize_id(t) != subject_id:
                    aliases.append(t)

    return subject_id


def ensure_concept(state, subject_id, concept_id):
    """
    Ensure a concept exists under a subject.
    Returns the concept_id on success, or None if the concept_id is invalid.
    Never creates a concept named 'none', 'null', etc.
    """
    subject_id = ensure_subject(state, subject_id)

    concept_id = normalize_id(concept_id)

    if not concept_id:
        return None

    concepts = state["subjects"][subject_id]["concepts"]

    # Resolve via concept aliases within subject
    for existing_id, cpt in concepts.items():
        if not isinstance(cpt, dict):
            continue
        aliases = [normalize_id(a) for a in (cpt.get("aliases") or [])]
        if concept_id in aliases:
            concept_id = existing_id
            break

    if concept_id not in concepts:
        parent_guess = None
        defaults = CONCEPT_PARENT_DEFAULTS.get(subject_id) or {}
        parent_guess = defaults.get(concept_id)
        active = state.get("active_session") or {}
        if not parent_guess and active.get("subject_id") == subject_id:
            cur = active.get("current_concept_id")
            if cur and cur in concepts and cur != concept_id:
                # new concept under current focus as soft parent only if default says so
                parent_guess = defaults.get(concept_id) or None
        if parent_guess and parent_guess not in concepts:
            parent_guess = None
        concepts[concept_id] = {
            "title": concept_id.replace("_", " ").title(),
            "knowledge": 0.0,
            "retrieval": 0.0,
            "application": 0.0,
            "explanation": 0.0,
            "transfer": 0.0,
            "misconceptions": [],
            "evidence": [],
            "last_practiced": None,
            "next_review": None,
            "review_count": 0,
            # FSRS fields
            "stability": 0.5,
            "difficulty": 5.0,
            "reps": 0,
            "lapses": 0,
            "fsrs_state": "new",
            "last_review": None,
            "last_grade": None,
            # Taxonomy
            "parent_concept_id": parent_guess,
            "aliases": [],
            "prerequisites": ([{"id": parent_guess, "strength": "soft"}] if parent_guess else []),
        }
    else:
        concepts[concept_id].setdefault("parent_concept_id", None)
        concepts[concept_id].setdefault("aliases", [])
        concepts[concept_id].setdefault("prerequisites", [])

    return concept_id


def find_matching_subjects(state, query, limit=5):
    """
    Fuzzy match a free-form query against existing subject ids and titles.
    Returns a list of (subject_id, score) sorted by score descending.
    """
    if not query or not state.get("subjects"):
        return []

    q = normalize_id(query)
    q_raw = query.strip().lower()
    results = []

    for sid, subject in state["subjects"].items():
        title = str(subject.get("title", "")).lower()
        title_norm = normalize_id(title)
        score = 0

        # Exact id match
        if q and q == sid:
            score = 100
        # Id contains query or vice versa
        elif q and (q in sid or sid in q):
            score = 80
        # Title exact / contains
        elif q_raw and q_raw == title:
            score = 90
        elif q_raw and (q_raw in title or title in q_raw):
            score = 70
        elif title_norm and q and (q in title_norm or title_norm in q):
            score = 60
        # Token overlap (simple)
        else:
            q_tokens = set(re.findall(r"[a-z0-9à-ÿ]+", q_raw))
            t_tokens = set(re.findall(r"[a-z0-9à-ÿ]+", title))
            if q_tokens and t_tokens:
                overlap = len(q_tokens & t_tokens)
                if overlap:
                    score = 40 + overlap * 10

        if score > 0:
            results.append((sid, score))

    results.sort(key=lambda x: (-x[1], x[0]))
    return results[:limit]


def clean_topic_phrase(topic):
    """Strip filler words so 'agent verder leren' → 'agent'."""
    topic = topic.strip(" .?!")
    # Remove trailing intent words
    topic = re.sub(
        r"\s+(verder(\s+leren)?|leren|doen|gaan|alsjeblieft|please|"
        r"nu|weer|vandaag|graag|even|nog|eens)$",
        "",
        topic,
        flags=re.IGNORECASE
    )
    # Remove leading filler
    topic = re.sub(
        r"^(?:gaan\s+)?(?:over\s+)?(?:het\s+)?(?:de\s+)?",
        "",
        topic,
        flags=re.IGNORECASE
    )
    # Remove leading "even" / "graag"
    topic = re.sub(r"^(?:even\s+|graag\s+)+", "", topic, flags=re.IGNORECASE)
    return topic.strip(" .?!")



def short_subject_title(raw: str | None) -> str:
    """Turn long NL ('ik wil leren over efficient vergaderen') into a short title.

    Used for subject title + id so the tree does not grow sentence-ids.
    """
    if not raw:
        return "general"
    t = str(raw).strip()
    # Prefer content after "leren over" / "about" (handles long wrappers)
    m = re.search(
        r"(?:leren\s+over|learn\s+about|about)\s+(.+)$",
        t,
        flags=re.IGNORECASE,
    )
    if m:
        t = m.group(1).strip()
    else:
        t = re.sub(
            r"^(?:ik\s+wil\s+)?(?:graag\s+)?(?:even\s+)?"
            r"(?:leren\s+)?(?:over|van|met)\s+",
            "",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(
            r"^(?:i\s+want\s+to\s+)?(?:learn\s+)?(?:about|with)\s+",
            "",
            t,
            flags=re.IGNORECASE,
        )
    t = re.sub(
        r"^(?:nieuw\s+onderwerp\s*:?\s*|new\s+subject\s*:?\s*|hoe\s+)",
        "",
        t,
        flags=re.IGNORECASE,
    )
    t = clean_topic_phrase(t)
    # Prefer calling clean after it's defined — handle below after clean_topic_phrase
    t = re.sub(r"\s+", " ", t).strip(" .?!,;:")
    words = t.split()
    # Drop trailing goal fluff / relative clauses
    stop = {
        "zodat", "om", "want", "en", "dan", "later", "zelf", "kunnen",
        "so", "that", "to", "and", "then", "werkt", "works", "in",
    }
    cut = []
    for w in words:
        if cut and w.lower() in stop:
            break
        cut.append(w)
        if len(cut) >= 4:
            break
    t = " ".join(cut).strip() or "general"
    if len(t) > 48:
        t = t[:48].rsplit(" ", 1)[0] or t[:48]
    return t


def detect_subject_intent(user_input):
    """
    Detect natural-language intent to continue / switch subject.
    Returns the extracted topic string or None.
    """
    import intent_phrases as IP
    topic = IP.detect_subject_topic(user_input)
    if not topic:
        return None
    topic = clean_topic_phrase(topic)
    if topic and len(topic) > 1:
        return topic
    return None




def is_list_subjects_query(user_input):
    """Detect natural language questions about available subjects."""
    import intent_phrases as IP
    return IP.is_list_subjects_query(user_input)



# ============================================================
# REVIEW SCHEDULING
# ============================================================

def average_mastery(concept):

    dimensions = [
        "knowledge",
        "retrieval",
        "application",
        "explanation",
        "transfer"
    ]

    values = []

    for dimension in dimensions:

        value = concept.get(
            dimension,
            0.0
        )

        if isinstance(value, (int, float)):
            values.append(
                max(0.0, min(1.0, float(value)))
            )

    if not values:
        return 0.0

    return sum(values) / len(values)


def has_open_misconception(concept, include_improving=False):
    """True if concept has unresolved misconceptions worth probing.

    By default only status=="open" counts. status=="improving" is progress —
    do not keep forcing MISCONCEPTION_CHECK every turn for those.
    """
    for item in concept.get("misconceptions") or []:
        if isinstance(item, dict):
            st = item.get("status", "open")
            if st == "resolved":
                continue
            if st == "improving" and not include_improving:
                continue
            if st in ("open", "improving"):
                return True
        elif isinstance(item, str):
            return True
    return False


def open_misconceptions(concept, severity=None, include_improving=False):
    """Return open misconception dicts; optional severity filter (high/medium/low)."""
    out = []
    for item in concept.get("misconceptions") or []:
        if not isinstance(item, dict):
            continue
        st = item.get("status", "open")
        if st == "resolved":
            continue
        if st == "improving" and not include_improving:
            continue
        if severity and str(item.get("severity", "")).lower() != severity.lower():
            continue
        out.append(item)
    return out


def get_focus_concept(state):
    """Return (subject_id, concept_id, concept_dict) for the active focus, or (None, None, None)."""
    active = state.get("active_session") or {}
    sid = active.get("subject_id")
    if not sid or sid not in state.get("subjects", {}):
        return None, None, None
    subject = state["subjects"][sid]
    concepts = subject.get("concepts") or {}
    cid = active.get("current_concept_id")
    if cid and cid in concepts:
        return sid, cid, concepts[cid]
    # Fall back to most recently practiced concept
    best_cid, best_t = None, ""
    for c_id, c in concepts.items():
        lp = c.get("last_practiced") or ""
        if lp >= best_t:
            best_t = lp
            best_cid = c_id
    if best_cid:
        return sid, best_cid, concepts[best_cid]
    return sid, None, None


# suggest_next_activity → policy.py


# ------------------------------------------------------------
# FSRS-inspired spaced repetition
# ------------------------------------------------------------
FSRS_REQUEST_RETENTION = 0.90
FSRS_MAX_INTERVAL_DAYS = 365.0
FSRS_MIN_STABILITY = 0.1


def ensure_fsrs_fields(concept):
    """Initialize FSRS fields; migrate coarse mastery → rough stability if needed."""
    if concept.get("stability") is None:
        mastery = average_mastery(concept)
        # Seed stability from existing mastery (days)
        if mastery >= 0.85:
            concept["stability"] = 14.0
        elif mastery >= 0.70:
            concept["stability"] = 7.0
        elif mastery >= 0.50:
            concept["stability"] = 3.0
        elif mastery >= 0.30:
            concept["stability"] = 1.5
        else:
            concept["stability"] = 0.5
    if concept.get("difficulty") is None:
        # Higher difficulty = harder card (1..10)
        mastery = average_mastery(concept)
        concept["difficulty"] = round(max(1.0, min(10.0, 10.0 - mastery * 8.0)), 2)
    concept.setdefault("reps", int(concept.get("review_count") or 0))
    concept.setdefault("lapses", 0)
    concept.setdefault("fsrs_state", "new" if concept.get("reps", 0) == 0 else "review")


def grade_from_assessment(concept, assessment):
    """
    Map tutor assessment → FSRS grade 1..4.
    1 Again, 2 Hard, 3 Good, 4 Easy.
    """
    dims_early = (assessment or {}).get("dimensions") or {}
    early_scores = [
        clamp(dims_early.get(d))
        for d in DIMENSIONS
        if clamp(dims_early.get(d)) is not None
    ]
    early_avg = sum(early_scores) / len(early_scores) if early_scores else None
    if has_open_misconception(concept) and open_misconceptions(concept, severity="high"):
        if early_avg is None or early_avg < 0.35:
            return 1  # Again — still struggling

    dims = (assessment or {}).get("dimensions") or {}
    scores = []
    for d in DIMENSIONS:
        v = clamp(dims.get(d))
        if v is not None:
            scores.append(v)
    if not scores:
        # fall back to stored mastery
        m = average_mastery(concept)
        if m < 0.30:
            return 1
        if m < 0.50:
            return 2
        if m < 0.80:
            return 3
        return 4

    avg = sum(scores) / len(scores)
    # penalize if transfer/explanation still zero while others high
    t = clamp(dims.get("transfer"))
    e = clamp(dims.get("explanation"))
    if avg < 0.25:
        return 1
    if avg < 0.45:
        return 2
    if avg >= 0.75 and (t is None or t >= 0.4) and (e is None or e >= 0.4):
        return 4
    return 3


def _next_interval_days(stability, retention=FSRS_REQUEST_RETENTION):
    """Days until retrievability falls to target retention: I = S * ln(R) / ln(0.9)."""
    if stability <= 0:
        return 0.5
    # When R=0.9, interval ≈ S
    import math
    try:
        interval = stability * (math.log(retention) / math.log(0.9))
    except (ValueError, ZeroDivisionError):
        interval = stability
    return max(0.5, min(FSRS_MAX_INTERVAL_DAYS, interval))


def schedule_fsrs(concept, grade):
    """
    Update stability/difficulty/next_review from grade (1..4).
    Inspired by FSRS-4.5 scheduling dynamics (simplified, dependency-free).
    """
    ensure_fsrs_fields(concept)
    import math

    grade = int(grade)
    if grade < 1:
        grade = 1
    if grade > 4:
        grade = 4

    S = float(concept["stability"])
    D = float(concept["difficulty"])
    reps = int(concept.get("reps") or 0)
    lapses = int(concept.get("lapses") or 0)

    # Elapsed days since last review
    elapsed = 0.0
    last = concept.get("last_review") or concept.get("last_practiced")
    if last:
        try:
            elapsed = max(0.0, (datetime.now() - datetime.fromisoformat(last)).total_seconds() / 86400.0)
        except Exception:
            elapsed = 0.0

    if grade == 1:  # Again
        lapses += 1
        reps = 0
        # Fail: increase difficulty, cut stability
        D = min(10.0, D + 0.8)
        S = max(FSRS_MIN_STABILITY, S * 0.25)
        concept["fsrs_state"] = "relearning"
        interval = min(1.0, _next_interval_days(S))
    elif grade == 2:  # Hard
        reps += 1
        D = min(10.0, D + 0.15)
        # modest growth, shorter than Good
        factor = 1.2 * (1.0 + (10.0 - D) / 20.0)
        if elapsed > 0 and S > 0:
            factor *= max(1.0, math.sqrt(elapsed / max(S, 0.5)))
        S = max(FSRS_MIN_STABILITY, S * factor)
        concept["fsrs_state"] = "review"
        interval = _next_interval_days(S) * 0.85
    elif grade == 3:  # Good
        reps += 1
        D = max(1.0, D - 0.05)
        factor = 1.6 * (1.0 + (10.0 - D) / 15.0)
        if elapsed > 0 and S > 0:
            factor *= max(1.0, math.sqrt(elapsed / max(S, 0.5)))
        S = max(FSRS_MIN_STABILITY, S * factor)
        concept["fsrs_state"] = "review"
        interval = _next_interval_days(S)
    else:  # Easy
        reps += 1
        D = max(1.0, D - 0.2)
        factor = 2.2 * (1.0 + (10.0 - D) / 12.0)
        if elapsed > 0 and S > 0:
            factor *= max(1.0, math.sqrt(elapsed / max(S, 0.5)))
        S = max(FSRS_MIN_STABILITY, S * factor)
        concept["fsrs_state"] = "review"
        interval = _next_interval_days(S) * 1.3

    # Open high-severity MC: never schedule further than 1 day
    if has_open_misconception(concept) and open_misconceptions(concept, severity="high"):
        interval = min(interval, 1.0)

    interval = max(0.5, min(FSRS_MAX_INTERVAL_DAYS, interval))

    concept["stability"] = round(S, 3)
    concept["difficulty"] = round(D, 2)
    concept["reps"] = reps
    concept["lapses"] = lapses
    concept["last_review"] = datetime.now().isoformat()
    concept["next_review"] = (
        datetime.now() + timedelta(days=interval)
    ).isoformat()
    concept["last_grade"] = grade
    return concept["next_review"]


def calculate_review_date(concept, assessment=None):
    """
    Schedule next review. Uses FSRS-inspired scheduler when assessment
    is available; otherwise seeds from mastery only.
    """
    if assessment is not None:
        grade = grade_from_assessment(concept, assessment)
        return schedule_fsrs(concept, grade)

    ensure_fsrs_fields(concept)
    interval = _next_interval_days(float(concept["stability"]))
    if has_open_misconception(concept):
        interval = min(interval, 1.0)
    return (datetime.now() + timedelta(days=interval)).isoformat()


def rebuild_review_queue(state):

    queue = []

    now = datetime.now()

    for subject_id, subject in state[
        "subjects"
    ].items():

        concepts = subject.get(
            "concepts",
            {}
        )

        for concept_id, concept in concepts.items():

            next_review = concept.get(
                "next_review"
            )

            if not next_review:
                continue

            try:
                review_time = datetime.fromisoformat(
                    next_review
                )
            except Exception:
                continue

            if review_time <= now:

                queue.append({
                    "subject_id": subject_id,
                    "concept_id": concept_id,
                    "priority": (
                        0
                        if has_open_misconception(
                            concept
                        )
                        else (
                            1
                            if average_mastery(
                                concept
                            ) < 0.50
                            else 2
                        )
                    )
                })

    queue.sort(
        key=lambda x: x["priority"]
    )

    state["review_queue"] = queue


# ============================================================
# STATE ASSESSMENT
# ============================================================

DIMENSIONS = [
    "knowledge",
    "retrieval",
    "application",
    "explanation",
    "transfer"
]

ACTIVITIES = [
    "DIAGNOSTIC",
    "RETRIEVAL",
    "APPLICATION",
    "EXPLANATION",
    "TRANSFER",
    "MISCONCEPTION_CHECK",
    "REVIEW"
]

# Dimension → preferred activity when that dimension is the weakest
DIM_TO_ACTIVITY = {
    "knowledge": "EXPLANATION",
    "retrieval": "RETRIEVAL",
    "application": "APPLICATION",
    "explanation": "EXPLANATION",
    "transfer": "TRANSFER",
}

# Below this average mastery, treat dimension as weak
WEAK_DIM_THRESHOLD = 0.45
# Prerequisite mastery below this → redirect focus to prereq
PREREQ_WEAK_THRESHOLD = 0.40


def find_weak_prerequisite(state, subject_id, concept_id, max_depth=4):
    """
    Walk hard (then soft) prerequisites; return deepest weak one.
    Returns (prereq_concept_id, avg_mastery, strength) or None.
    """
    subject = (state.get("subjects") or {}).get(subject_id) or {}
    concepts = subject.get("concepts") or {}
    if concept_id not in concepts:
        return None

    visited = set()
    best = None  # deepest weak

    def walk(cid, depth, inherited_strength):
        nonlocal best
        if depth > max_depth or cid in visited:
            return
        visited.add(cid)
        concept = concepts.get(cid)
        if not concept:
            return
        for edge in concept.get("prerequisites") or []:
            if isinstance(edge, str):
                pre_id, strength = normalize_id(edge), "soft"
            elif isinstance(edge, dict):
                pre_id = normalize_id(edge.get("id") or edge.get("concept_id"))
                strength = str(edge.get("strength") or "soft").lower()
                if strength not in ("hard", "soft"):
                    strength = "soft"
            else:
                continue
            if not pre_id or pre_id not in concepts or pre_id == cid:
                continue
            pre = concepts[pre_id]
            avg = average_mastery(pre)
            # Open high MC on prereq counts as weak
            weak = avg < PREREQ_WEAK_THRESHOLD or bool(
                open_misconceptions(pre, severity="high")
            )
            if weak:
                # Prefer deeper nodes; hard over soft at same depth
                rank = (depth, 1 if strength == "hard" else 0, -avg)
                if best is None or rank > best[0]:
                    best = (rank, pre_id, avg, strength)
            walk(pre_id, depth + 1, strength)

    walk(concept_id, 1, "soft")
    if not best:
        return None
    _, pre_id, avg, strength = best
    return pre_id, avg, strength


def apply_prerequisite_proposals(state, subject_id, concept_id, prereq_list):
    """
    Attach prerequisite edges to a concept. Conservative: only existing ids.
    prereq_list: ["other_id", ...] or [{"id": "...", "strength": "hard"|"soft"}]
    """
    if not prereq_list or not subject_id or not concept_id:
        return []
    subject = (state.get("subjects") or {}).get(subject_id)
    if not subject:
        return []
    concepts = subject.get("concepts") or {}
    if concept_id not in concepts:
        return []
    concept = concepts[concept_id]
    edges = concept.setdefault("prerequisites", [])
    existing = set()
    for e in edges:
        if isinstance(e, str):
            existing.add(normalize_id(e))
        elif isinstance(e, dict):
            existing.add(normalize_id(e.get("id") or e.get("concept_id")))

    notes = []
    for item in prereq_list:
        if isinstance(item, str):
            pid, strength = normalize_id(item), "soft"
        elif isinstance(item, dict):
            pid = normalize_id(item.get("id") or item.get("concept_id"))
            strength = str(item.get("strength") or "soft").lower()
            if strength not in ("hard", "soft"):
                strength = "soft"
        else:
            continue
        if not pid or pid == concept_id or pid not in concepts:
            continue
        if pid in existing:
            # Upgrade soft → hard if proposed stronger; never downgrade.
            if strength == "hard":
                for e in edges:
                    if isinstance(e, dict):
                        eid = normalize_id(e.get("id") or e.get("concept_id") or "")
                        if eid == pid and str(e.get("strength") or "soft").lower() != "hard":
                            e["strength"] = "hard"
                            notes.append(f"prereq upgrade: {concept_id} ← {pid} (hard)")
                    elif isinstance(e, str) and normalize_id(e) == pid:
                        idx = edges.index(e)
                        edges[idx] = {"id": pid, "strength": "hard"}
                        notes.append(f"prereq upgrade: {concept_id} ← {pid} (hard)")
            continue
        # No immediate cycle: prereq must not list concept as its prereq
        pre_edges = concepts[pid].get("prerequisites") or []
        cycle = False
        for pe in pre_edges:
            pe_id = normalize_id(pe if isinstance(pe, str) else (pe.get("id") or ""))
            if pe_id == concept_id:
                cycle = True
                break
        if cycle:
            continue
        edges.append({"id": pid, "strength": strength})
        existing.add(pid)
        notes.append(f"prereq: {concept_id} ← {pid} ({strength})")
    return notes


def clamp(value):

    try:
        value = float(value)
    except Exception:
        return None

    return max(
        0.0,
        min(1.0, value)
    )


# ============================================================
# NAMED MISCONCEPTION CATALOGUE (Phase C)
# ============================================================

_catalog_cache = None


def load_misconception_catalog(force_reload=False):
    """Load named MC catalogue from JSON. Cached after first read."""
    global _catalog_cache
    if _catalog_cache is not None and not force_reload:
        return _catalog_cache
    if not CATALOG_FILE.exists():
        _catalog_cache = {"version": 1, "entries": []}
        return _catalog_cache
    try:
        with open(CATALOG_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {"entries": []}
        data.setdefault("entries", [])
        _catalog_cache = data
    except Exception:
        _catalog_cache = {"version": 1, "entries": []}
    return _catalog_cache


def catalog_entries_for(subject_id=None, concept_id=None):
    """Return catalogue entries relevant to subject and/or concept."""
    cat = load_misconception_catalog()
    out = []
    for e in cat.get("entries") or []:
        if not isinstance(e, dict) or not e.get("id"):
            continue
        subjects = e.get("subjects") or []
        concepts = e.get("concepts") or []
        if subject_id and subjects and subject_id not in subjects:
            continue
        if concept_id and concepts and concept_id not in concepts:
            # still allow if no concept filter on entry and subject matched
            if concepts:
                continue
        out.append(e)
    return out


def find_catalog_entry(entry_id=None, description=None, subject_id=None, concept_id=None):
    """
    Resolve a catalogue entry by id or fuzzy description match.
    Returns entry dict or None. Prefers id. Abstains if no good match.
    """
    entries = catalog_entries_for(subject_id, concept_id)
    if not entries:
        entries = load_misconception_catalog().get("entries") or []

    if entry_id:
        eid = str(entry_id).strip()
        for e in entries:
            if e.get("id") == eid:
                return e
        # global fallback by id
        for e in load_misconception_catalog().get("entries") or []:
            if e.get("id") == eid:
                return e

    if not description:
        return None

    desc_norm = re.sub(r"\s+", " ", str(description).lower()).strip()
    desc_norm = (
        desc_norm.replace("vier", "4").replace("twee", "2")
        .replace("één", "1").replace(" een ", " 1 ")
    )
    desc_tokens = set(re.findall(r"[a-z0-9à-ÿ]+", desc_norm))
    best, best_score = None, 0.0

    for e in entries:
        kws = e.get("keywords") or []
        if kws:
            kw_ok = True
            for k in kws:
                k_n = re.sub(r"\s+", " ", str(k).lower()).replace("vier", "4")
                if k_n not in desc_norm:
                    kw_ok = False
                    break
            if kw_ok:
                return e

        candidates = [
            str(e.get("label") or ""),
            str(e.get("pattern") or ""),
            str(e.get("id") or "").replace("_", " ").lower(),
        ]
        for c in candidates:
            c_norm = re.sub(r"\s+", " ", c.lower()).strip()
            c_norm = c_norm.replace("vier", "4").replace("twee", "2")
            if not c_norm:
                continue
            if c_norm in desc_norm or desc_norm in c_norm:
                return e
            c_tokens = set(re.findall(r"[a-z0-9à-ÿ]+", c_norm))
            if desc_tokens and c_tokens:
                score = len(desc_tokens & c_tokens) / max(len(desc_tokens), len(c_tokens))
                if score > best_score:
                    best_score = score
                    best = e

    if best and best_score >= 0.40:
        return best
    return None


# Auto-promotion thresholds (learner never configures these)
MC_PROMOTE_MIN_SEEN = 3          # same fingerprint seen this many times
MC_PROMOTE_MIN_SUBJECTS = 2      # OR across this many subjects
MC_PROMOTE_AUTO_COMMIT = True    # write into misconception_catalog.json when ready


def _mc_fingerprint(description, catalog_id=None):
    if catalog_id:
        return f"id:{catalog_id}"
    desc = re.sub(r"\s+", " ", str(description or "").lower()).strip()
    desc = desc.replace("vier", "4").replace("twee", "2")
    tokens = re.findall(r"[a-z0-9à-ÿ]+", desc)
    # keep content words, drop very short noise
    tokens = [t for t in tokens if len(t) > 2][:12]
    return "fp:" + "_".join(tokens[:8]) if tokens else ""


def scan_misconception_clusters(state):
    """
    Group open/known MCs across all subjects by fingerprint or catalog id.
    Returns list of cluster dicts.
    """
    clusters = {}
    for sid, sub in (state.get("subjects") or {}).items():
        if not isinstance(sub, dict):
            continue
        for cid, concept in (sub.get("concepts") or {}).items():
            if not isinstance(concept, dict):
                continue
            for m in concept.get("misconceptions") or []:
                if not isinstance(m, dict):
                    continue
                if m.get("status") == "resolved":
                    continue
                mid = m.get("id")
                desc = m.get("description") or ""
                fp = _mc_fingerprint(desc, mid)
                if not fp:
                    continue
                cl = clusters.setdefault(fp, {
                    "fingerprint": fp,
                    "catalog_id": mid,
                    "description": desc or mid,
                    "severity": m.get("severity") or "medium",
                    "count": 0,
                    "subjects": set(),
                    "concepts": set(),
                    "examples": [],
                })
                cl["count"] += 1
                cl["subjects"].add(sid)
                cl["concepts"].add(f"{sid}/{cid}")
                if mid:
                    cl["catalog_id"] = mid
                if len(cl["examples"]) < 3 and desc:
                    cl["examples"].append(desc)
    # freeze sets for JSON
    out = []
    for cl in clusters.values():
        out.append({
            **cl,
            "subjects": sorted(cl["subjects"]),
            "concepts": sorted(cl["concepts"]),
            "n_subjects": len(cl["subjects"]),
        })
    return out


def update_pending_catalog(state):
    """
    Refresh meta.pending_catalog from clusters that look like repeated MCs.
    Already-catalogued ids are skipped (they already have a stable id).
    Returns list of new/updated pending entries.
    """
    state.setdefault("meta", {"pending_catalog": [], "taxonomy_events": []})
    pending = state["meta"].setdefault("pending_catalog", [])
    by_fp = {p.get("fingerprint"): p for p in pending if p.get("fingerprint")}

    clusters = scan_misconception_clusters(state)
    changed = []
    for cl in clusters:
        # Skip if already has catalog id and is in file
        if cl.get("catalog_id"):
            cat = find_catalog_entry(entry_id=cl["catalog_id"])
            if cat:
                continue
        if cl["count"] < MC_PROMOTE_MIN_SEEN and cl["n_subjects"] < MC_PROMOTE_MIN_SUBJECTS:
            continue
        fp = cl["fingerprint"]
        entry = by_fp.get(fp) or {
            "fingerprint": fp,
            "proposed_id": None,
            "description": cl["description"],
            "severity": cl["severity"],
            "subjects": [],
            "concepts": [],
            "count": 0,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
        }
        entry["description"] = cl["description"] or entry.get("description")
        entry["severity"] = cl.get("severity") or entry.get("severity")
        entry["subjects"] = sorted(set(entry.get("subjects") or []) | set(cl["subjects"]))
        entry["concepts"] = sorted(set(entry.get("concepts") or []) | set(cl["concepts"]))
        entry["count"] = max(int(entry.get("count") or 0), cl["count"])
        entry["updated_at"] = datetime.now().isoformat()
        if not entry.get("proposed_id"):
            # Derive a stable-ish id from fingerprint
            raw = re.sub(r"^fp:", "", fp).upper()
            raw = re.sub(r"[^A-Z0-9]+", "_", raw)[:40].strip("_")
            entry["proposed_id"] = f"M_AUTO_{raw}" if raw else None
        by_fp[fp] = entry
        changed.append(entry)

    state["meta"]["pending_catalog"] = list(by_fp.values())[-50:]
    return changed


def commit_pending_to_catalog(state, min_count=None):
    """
    Promote pending entries into misconception_catalog.json (multi-subject).
    Returns number of entries committed.
    """
    if not MC_PROMOTE_AUTO_COMMIT:
        return 0
    min_count = min_count if min_count is not None else MC_PROMOTE_MIN_SEEN
    cat = load_misconception_catalog(force_reload=True)
    existing_ids = {e.get("id") for e in (cat.get("entries") or []) if e.get("id")}
    committed = 0

    for entry in list(state.get("meta", {}).get("pending_catalog") or []):
        if entry.get("status") == "committed":
            continue
        if int(entry.get("count") or 0) < min_count and len(entry.get("subjects") or []) < MC_PROMOTE_MIN_SUBJECTS:
            continue
        pid = entry.get("proposed_id")
        if not pid or pid in existing_ids:
            if pid in existing_ids:
                entry["status"] = "committed"
                entry["catalog_id"] = pid
            continue

        # concept ids without subject prefix
        concepts = []
        for c in entry.get("concepts") or []:
            if "/" in c:
                concepts.append(c.split("/", 1)[1])
            else:
                concepts.append(c)
        concepts = sorted(set(concepts))

        new_e = {
            "id": pid,
            "concepts": concepts,
            "subjects": list(entry.get("subjects") or []),
            "label": (entry.get("description") or pid)[:80],
            "pattern": f"Auto-promoted from learner evidence (seen {entry.get('count')}×).",
            "keywords": [],
            "severity": entry.get("severity") or "medium",
            "remediation_hint": "Stel een gerichte Socratische vraag die dit misverstand blootlegt; geef niet meteen het antwoord.",
            "auto": True,
        }
        cat.setdefault("entries", []).append(new_e)
        existing_ids.add(pid)
        entry["status"] = "committed"
        entry["catalog_id"] = pid
        entry["committed_at"] = datetime.now().isoformat()
        committed += 1

        # Stamp open MCs in state with this id where fingerprint matches
        fp = entry.get("fingerprint")
        for sid, sub in (state.get("subjects") or {}).items():
            for cid, concept in (sub.get("concepts") or {}).items():
                for m in concept.get("misconceptions") or []:
                    if not isinstance(m, dict) or m.get("id"):
                        continue
                    if _mc_fingerprint(m.get("description"), None) == fp:
                        m["id"] = pid

        state.setdefault("meta", {}).setdefault("taxonomy_events", []).append({
            "date": datetime.now().isoformat(),
            "type": "mc_catalog_commit",
            "id": pid,
            "subjects": entry.get("subjects"),
        })

    if committed:
        # Trim events
        events = state["meta"].get("taxonomy_events") or []
        state["meta"]["taxonomy_events"] = events[-40:]
        try:
            atomic_save_json(CATALOG_FILE, cat)
            load_misconception_catalog(force_reload=True)
        except Exception:
            pass
    return committed


def maybe_curate_misconceptions(state):
    """Run pending update + optional auto-commit. Called after assessments."""
    hygiene_misconceptions(state)
    update_pending_catalog(state)
    return commit_pending_to_catalog(state)


def hygiene_misconceptions(state):
    """Dedupe, merge near-duplicates, age out stale opens — prevent MC wildgrowth.

    - Same fingerprint within one concept → keep newest, merge severity (max)
    - Near-duplicate descriptions (token Jaccard ≥ 0.55) → merge into one
    - Medium/low open older than 14 days → improving
    - Medium/low open older than 45 days → resolved (noise)
    - High open older than 60 days with no evidence string → improving
    - Cap still applied in prune_learner_state
    """
    if not isinstance(state, dict):
        return 0
    now = datetime.now()
    changed = 0

    def _age_days(m):
        created = m.get("created_at")
        if not created:
            return 0
        try:
            dt = datetime.fromisoformat(str(created).replace("Z", ""))
            return max(0, (now - dt).days)
        except Exception:
            return 0

    def _sev_rank(s):
        return {"high": 3, "medium": 2, "low": 1}.get(str(s or "medium").lower(), 2)

    for sid, sub in (state.get("subjects") or {}).items():
        if not isinstance(sub, dict):
            continue
        for cid, concept in (sub.get("concepts") or {}).items():
            if not isinstance(concept, dict):
                continue
            mcs = concept.get("misconceptions")
            if not isinstance(mcs, list) or not mcs:
                continue

            # 1) Age statuses
            for m in mcs:
                if not isinstance(m, dict):
                    continue
                st = m.get("status", "open")
                if st == "resolved":
                    continue
                age = _age_days(m)
                sev = str(m.get("severity") or "medium").lower()
                if st == "open" and sev in ("medium", "low") and age >= 7:
                    m["status"] = "improving"
                    m["resolved_hint"] = m.get("resolved_hint") or "auto: aged open→improving"
                    changed += 1
                elif st in ("open", "improving") and sev in ("medium", "low") and age >= 21:
                    m["status"] = "resolved"
                    m["resolved_hint"] = m.get("resolved_hint") or "auto: stale MC closed"
                    changed += 1
                elif st == "open" and sev == "high" and age >= 30:
                    # High stays open longer, but not forever without recovery
                    m["status"] = "improving"
                    m["resolved_hint"] = m.get("resolved_hint") or "auto: aged high→improving"
                    changed += 1
                elif st == "improving" and sev == "high" and age >= 60:
                    m["status"] = "resolved"
                    m["resolved_hint"] = m.get("resolved_hint") or "auto: stale high closed"
                    changed += 1

            # 2) Dedupe by fingerprint / near-duplicate description
            kept = []
            for m in mcs:
                if not isinstance(m, dict):
                    kept.append(m)
                    continue
                fp = _mc_fingerprint(m.get("description"), m.get("id"))
                desc_tokens = set(re.findall(r"[a-z0-9à-ÿ]+", str(m.get("description") or "").lower()))
                merged = False
                for k in kept:
                    if not isinstance(k, dict):
                        continue
                    if k.get("status") == "resolved" and m.get("status") != "resolved":
                        # prefer keeping active over resolved duplicate
                        pass
                    kfp = _mc_fingerprint(k.get("description"), k.get("id"))
                    if fp and kfp and fp == kfp:
                        # merge into k
                        if _sev_rank(m.get("severity")) > _sev_rank(k.get("severity")):
                            k["severity"] = m.get("severity")
                        # keep more active status
                        order = {"open": 0, "improving": 1, "resolved": 2}
                        if order.get(m.get("status", "open"), 9) < order.get(k.get("status", "open"), 9):
                            k["status"] = m.get("status")
                        if m.get("id") and not k.get("id"):
                            k["id"] = m.get("id")
                        if m.get("evidence") and not k.get("evidence"):
                            k["evidence"] = m.get("evidence")
                        merged = True
                        changed += 1
                        break
                    k_tokens = set(re.findall(r"[a-z0-9à-ÿ]+", str(k.get("description") or "").lower()))
                    if desc_tokens and k_tokens:
                        j = len(desc_tokens & k_tokens) / max(len(desc_tokens | k_tokens), 1)
                        d1 = str(m.get("description") or "").lower()[:80]
                        d2 = str(k.get("description") or "").lower()[:80]
                        prefix_hit = len(d1) > 30 and (d1 in d2 or d2 in d1)
                        if j >= 0.45 or prefix_hit:
                            if _sev_rank(m.get("severity")) > _sev_rank(k.get("severity")):
                                k["severity"] = m.get("severity")
                            order = {"open": 0, "improving": 1, "resolved": 2}
                            if order.get(m.get("status", "open"), 9) < order.get(k.get("status", "open"), 9):
                                k["status"] = m.get("status")
                            # prefer longer description
                            if len(str(m.get("description") or "")) > len(str(k.get("description") or "")):
                                k["description"] = m.get("description")
                            if m.get("id") and not k.get("id"):
                                k["id"] = m.get("id")
                            merged = True
                            changed += 1
                            break
                if not merged:
                    kept.append(m)
            concept["misconceptions"] = kept
    return changed


# Default concept parent map (subject-local). Used when parent_concept_id is null.

def ensure_concept_tree(state, subject_id=None):
    """Fill parent_concept_id from defaults + session focus; no cycles.

    Also adds soft related links between sibling concepts under same parent.
    Safe to call often; only writes when parent is missing.
    """
    subjects = state.get("subjects") or {}
    sids = [subject_id] if subject_id else list(subjects.keys())
    notes = []
    for sid in sids:
        sid = normalize_id(sid) if sid else None
        if not sid or sid not in subjects:
            continue
        concepts = subjects[sid].get("concepts") or {}
        defaults = CONCEPT_PARENT_DEFAULTS.get(sid) or {}
        # Also: if current focus has no parent and we just came from another concept, soft-link
        active = state.get("active_session") or {}
        focus = active.get("current_concept_id")
        for cid, cpt in concepts.items():
            if not isinstance(cpt, dict):
                continue
            parent = cpt.get("parent_concept_id")
            if parent:
                # validate still exists
                if parent not in concepts:
                    cpt["parent_concept_id"] = None
                    parent = None
                else:
                    continue
            # defaults table
            want = defaults.get(cid)
            if want and want in concepts and want != cid:
                cpt["parent_concept_id"] = want
                notes.append(f"{sid}/{cid} → {want}")
                continue
            # heuristic: if name contains known parent token
            for p_candidate in concepts:
                if p_candidate == cid:
                    continue
                if p_candidate in cid or (len(p_candidate) > 4 and p_candidate in str(cpt.get("title") or "").lower().replace(" ", "_")):
                    # weak; only if default missing
                    pass
        # prerequisites soft: child should list parent as soft prereq
        for cid, cpt in concepts.items():
            if not isinstance(cpt, dict):
                continue
            parent = cpt.get("parent_concept_id")
            if not parent or parent not in concepts:
                continue
            prereqs = cpt.setdefault("prerequisites", [])
            # normalize to list of {id, strength}
            ids = set()
            for p in prereqs:
                if isinstance(p, str):
                    ids.add(normalize_id(p))
                elif isinstance(p, dict) and p.get("id"):
                    ids.add(normalize_id(p["id"]))
            if parent not in ids:
                prereqs.append({"id": parent, "strength": "soft"})
                notes.append(f"prereq soft: {cid} needs {parent}")
    if notes:
        state.setdefault("meta", {}).setdefault("taxonomy_events", []).append({
            "date": datetime.now().isoformat(),
            "type": "concept_tree",
            "notes": notes[:20],
        })
        events = state["meta"].get("taxonomy_events") or []
        state["meta"]["taxonomy_events"] = events[-40:]
    return notes


def link_subjects(state, child_id, parent_id, related=False):
    """
    Set parent_id or add related link. Conservative; no cycles.
    Returns True if changed.
    """
    child_id = normalize_id(child_id)
    parent_id = normalize_id(parent_id)
    subjects = state.get("subjects") or {}
    if child_id not in subjects or parent_id not in subjects:
        return False
    if child_id == parent_id:
        return False
    child = subjects[child_id]
    parent = subjects[parent_id]
    if related:
        rel = child.setdefault("related", [])
        if parent_id not in rel:
            rel.append(parent_id)
        rel_p = parent.setdefault("related", [])
        if child_id not in rel_p:
            rel_p.append(child_id)
        return True
    # hierarchy
    if parent.get("parent_id") == child_id:
        return False
    child["parent_id"] = parent_id
    state.setdefault("meta", {}).setdefault("taxonomy_events", []).append({
        "date": datetime.now().isoformat(),
        "type": "subject_parent",
        "child": child_id,
        "parent": parent_id,
    })
    return True


def catalog_prompt_slice(subject_id=None, concept_id=None, max_entries=8):
    """Compact catalogue slice for the system prompt (closed-set diagnosis)."""
    entries = catalog_entries_for(subject_id, concept_id)[:max_entries]
    return [
        {
            "id": e.get("id"),
            "label": e.get("label"),
            "severity": e.get("severity", "medium"),
            "hint": (e.get("remediation_hint") or "")[:120],
        }
        for e in entries
    ]


def update_dimension(
    old_value,
    new_value
):
    """
    Conservative incremental update.

    One LLM assessment cannot suddenly change a concept
    from 0.1 to 0.9.
    """

    new_value = clamp(new_value)

    if new_value is None:
        return old_value

    old_value = clamp(old_value)

    if old_value is None:
        old_value = 0.0

    delta = new_value - old_value

    # Maximum movement per answer
    max_delta = 0.10

    if delta > max_delta:
        delta = max_delta

    if delta < -max_delta:
        delta = -max_delta

    return round(
        old_value + delta,
        3
    )



def _auto_resolve_misconceptions(concept, assessment, verdict=None):
    """Demote open MCs when the learner demonstrates recovery.

    Domain-agnostic: uses verdict, mastery, and LLM-reported MC status —
    never topic-specific keyword lists.
    """
    if not concept:
        return 0
    changed = 0
    dims = (assessment or {}).get("dimensions") or {}
    scores = [clamp(dims.get(d)) for d in DIMENSIONS if clamp(dims.get(d)) is not None]
    mastery = average_mastery(concept)
    turn_ok = (sum(scores) / len(scores)) >= 0.45 if scores else False
    verdict = str(verdict or (assessment or {}).get("verdict") or "").lower()
    solid = (
        verdict in ("correct", "true", "ok")
        or mastery >= 0.45
        or turn_ok
    )

    # Explicit statuses from model assessment first
    for item in (assessment or {}).get("misconceptions") or []:
        if not isinstance(item, dict):
            continue
        want = str(item.get("status") or "").lower()
        if want not in ("resolved", "improving"):
            continue
        for m in concept.get("misconceptions") or []:
            if not isinstance(m, dict):
                continue
            if m.get("status") == "resolved":
                continue
            match = False
            if item.get("id") and item.get("id") == m.get("id"):
                match = True
            else:
                idesc = str(item.get("description") or "").lower()
                desc = str(m.get("description") or "").lower()
                if idesc and desc and (idesc[:40] in desc or desc[:40] in idesc):
                    match = True
            if match and m.get("status") != want:
                m["status"] = want
                m["resolved_hint"] = m.get("resolved_hint") or f"auto: assessment→{want}"
                changed += 1

    if not solid:
        return changed

    # After a solid turn: open medium/low → improving; high → improving
    # if mastery already decent. Full resolve needs stronger mastery.
    for m in concept.get("misconceptions") or []:
        if not isinstance(m, dict):
            continue
        st = m.get("status", "open")
        if st == "resolved":
            continue
        sev = str(m.get("severity") or "medium").lower()
        if st == "open":
            if sev in ("medium", "low") and (mastery >= 0.40 or turn_ok or verdict in ("correct", "true", "ok")):
                m["status"] = "improving"
                m["resolved_hint"] = m.get("resolved_hint") or "auto: solid turn→improving"
                changed += 1
            elif sev == "high" and mastery >= 0.50:
                m["status"] = "improving"
                m["resolved_hint"] = m.get("resolved_hint") or "auto: mastery≥0.5 high→improving"
                changed += 1
        if m.get("status") == "improving" and mastery >= 0.60 and verdict in ("correct", "true", "ok"):
            m["status"] = "resolved"
            m["resolved_hint"] = m.get("resolved_hint") or "auto: mastery≥0.6 + correct→resolved"
            changed += 1
    return changed


# Phase A/A2 — learner_signal + gap card (learning plan, not truth source)
LEARNER_SIGNALS = (
    "correct",
    "partial",
    "stuck",
    "challenges_tutor",
    "confused_by_tutor",
)
GAP_CARD_STATUSES = (
    "model_only",
    "source_backed",
    "disputed",
    "human_checked",
)
# Pedagogical probe shape (domain-agnostic). After the learner demonstrates a
# point, policy rotates away from pure "restate the key".
PROBE_TYPES = ("restate", "missing_piece", "apply", "contrast", "predict")
GAP_PROGRESS = ("open", "partial_ok", "demonstrated", "closed")


def normalize_learner_signal(raw) -> str | None:
    """Map free-form model output to a canonical learner_signal enum."""
    if raw is None:
        return None
    s = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "ok": "correct",
        "true": "correct",
        "right": "correct",
        "wrong": "stuck",  # not a signal we use; treat as struggle
        "incorrect": "stuck",
        "dont_know": "stuck",
        "no_idea": "stuck",
        "challenge": "challenges_tutor",
        "challenges": "challenges_tutor",
        "correction": "challenges_tutor",
        "confused": "confused_by_tutor",
        "confusion": "confused_by_tutor",
        "repetition": "correct",  # treated via phrase path; not a public signal
        "repetition_feedback": "correct",
    }
    if s in aliases:
        s = aliases[s]
    if s in LEARNER_SIGNALS:
        return s
    return None


def next_probe_type(current: str | None) -> str:
    """Rotate probe shape forward (restate → apply → contrast → predict → …)."""
    order = ["restate", "apply", "contrast", "predict"]
    cur = (current or "restate").strip().lower()
    if cur == "missing_piece":
        return "apply"
    if cur not in order:
        return "apply"
    i = order.index(cur)
    return order[min(i + 1, len(order) - 1)]


def mark_gap_progress(active, progress: str, *, probe_type: str | None = None) -> None:
    """Update open thread learning progress (pedagogy ≠ knowledge verification)."""
    if progress not in GAP_PROGRESS:
        return
    ot = get_open_thread(active)
    if not ot:
        return
    ot["progress"] = progress
    if probe_type and probe_type in PROBE_TYPES:
        ot["last_probe_type"] = probe_type
    gc = ot.get("gap_card")
    if isinstance(gc, dict):
        gc["progress"] = progress
        if probe_type and probe_type in PROBE_TYPES:
            gc["last_probe_type"] = probe_type


def apply_learner_signal(state, assessment) -> str | None:
    """Apply assessment.learner_signal → active_session flags for the *next* policy turn.

    Domain-agnostic. Phrase lists remain a backup before the LLM responds;
    this is the structured signal after the model classified the learner turn.

    Phase A2: partial does NOT automatically force_scaffold (that caused echo
    restate loops). Correct / solid partial → must_advance + new probe type.
    """
    if not isinstance(assessment, dict):
        return None
    sig = normalize_learner_signal(assessment.get("learner_signal"))
    if not sig:
        return None
    active = state.setdefault("active_session", {})
    if not isinstance(active, dict):
        return None
    active["last_learner_signal"] = sig
    ot = get_open_thread(active)
    last_probe = None
    if ot:
        last_probe = ot.get("last_probe_type")
        gc = ot.get("gap_card") if isinstance(ot.get("gap_card"), dict) else {}
        last_probe = last_probe or (gc or {}).get("last_probe_type") or "restate"

    # Reset soft flags; signal sets what this turn means for the next decision
    if sig == "stuck":
        active["stuck_signal"] = True
        active["force_scaffold"] = True
        active["must_advance"] = False
        active["confused_by_tutor"] = False
        active["partial_missing"] = False
        active["prefer_probe_type"] = "missing_piece"
    elif sig == "partial":
        # Mostly right, one gap left — NOT a full stuck scaffold / restate loop
        active["stuck_signal"] = False
        active["force_scaffold"] = False
        active["confused_by_tutor"] = False
        active["partial_missing"] = True
        # If we already restated once, rotate to apply/contrast instead of echo
        if last_probe in ("restate", None, "") or (ot or {}).get("progress") in (
            "partial_ok",
            "demonstrated",
        ):
            active["must_advance"] = True
            active["prefer_probe_type"] = next_probe_type(last_probe or "restate")
        else:
            active["must_advance"] = False
            active["prefer_probe_type"] = "missing_piece"
        if ot:
            mark_gap_progress(active, "partial_ok", probe_type=last_probe or "restate")
    elif sig == "challenges_tutor":
        active["learner_correction"] = True
        active["force_scaffold"] = True
        active["stuck_signal"] = True
        active["must_advance"] = False
        active["confused_by_tutor"] = False
        active["partial_missing"] = False
        # Epistemic: mark gap card disputed if present
        if ot and isinstance(ot.get("gap_card"), dict):
            ot["gap_card"]["status"] = "disputed"
    elif sig == "confused_by_tutor":
        active["confused_by_tutor"] = True
        active["stuck_signal"] = True
        active["force_scaffold"] = True
        active["must_advance"] = False
        active["partial_missing"] = False
        active["prefer_probe_type"] = "missing_piece"
    elif sig == "correct":
        active["stuck_signal"] = False
        active["force_scaffold"] = False
        active["confused_by_tutor"] = False
        active["must_advance"] = True
        active["partial_missing"] = False
        active["prefer_probe_type"] = next_probe_type(last_probe or "restate")
        mark_gap_progress(active, "demonstrated", probe_type=active["prefer_probe_type"])
    return sig


def empty_gap_card() -> dict:
    return {
        "target": None,
        "key": None,
        "expected_answer": None,
        "scaffold_ladder": [],
        "status": "model_only",
        "sources": [],
        "retracted_claims": [],
        "progress": "open",
        "last_probe_type": "restate",
    }


def merge_gap_card_from_assessment(state, assessment) -> dict | None:
    """Merge optional assessment.gap_card onto the current open thread.

    The card is a *learning plan*, not a truth oracle. Default status is
    model_only (LLM proposal). Later verification/RAG may set source_backed.
    """
    if not isinstance(assessment, dict):
        return None
    raw = assessment.get("gap_card")
    if not isinstance(raw, dict) or not raw:
        return None
    active = state.get("active_session") or {}
    ot = get_open_thread(active)
    if not ot:
        return None
    card = ot.get("gap_card") if isinstance(ot.get("gap_card"), dict) else empty_gap_card()
    for field in ("target", "key", "expected_answer"):
        val = raw.get(field)
        if val is not None and str(val).strip():
            card[field] = str(val).strip()[:400]
    ladder = raw.get("scaffold_ladder") or raw.get("ladder")
    if isinstance(ladder, list) and ladder:
        card["scaffold_ladder"] = [str(x).strip()[:200] for x in ladder if str(x).strip()][:6]
    st = str(raw.get("status") or card.get("status") or "model_only").strip().lower()
    # Model must not self-promote to verified/source_backed — only Python/verifier may
    if st in ("source_backed", "human_checked", "verified"):
        st = card.get("status") or "model_only"
        if st not in GAP_CARD_STATUSES:
            st = "model_only"
    elif st not in GAP_CARD_STATUSES:
        st = "model_only"
    if active.get("learner_correction") or normalize_learner_signal(assessment.get("learner_signal")) == "challenges_tutor":
        st = "disputed"
    card["status"] = st
    # sources only appended when already present (verifier later); ignore model-invented URLs
    if isinstance(card.get("sources"), list) and not card["sources"]:
        card["sources"] = []
    retracted = raw.get("retracted_claims")
    if isinstance(retracted, list) and retracted:
        prev = list(card.get("retracted_claims") or [])
        for r in retracted:
            t = str(r).strip()[:240]
            if t and t not in prev:
                prev.append(t)
        card["retracted_claims"] = prev[-12:]
    # Preserve pedagogical progress fields (learning state ≠ knowledge status)
    if isinstance(ot.get("gap_card"), dict):
        prev = ot["gap_card"]
        if prev.get("progress") and not card.get("progress"):
            card["progress"] = prev.get("progress")
        if prev.get("last_probe_type") and not card.get("last_probe_type"):
            card["last_probe_type"] = prev.get("last_probe_type")
    if raw.get("progress") in GAP_PROGRESS:
        # Model may propose progress; only accept non-closed upgrades from model
        prop = raw.get("progress")
        if prop in ("open", "partial_ok", "demonstrated"):
            card["progress"] = prop
    if str(raw.get("last_probe_type") or "").lower() in PROBE_TYPES:
        card["last_probe_type"] = str(raw.get("last_probe_type")).lower()
    ot["gap_card"] = card
    if card.get("progress"):
        ot["progress"] = card["progress"]
    if card.get("last_probe_type"):
        ot["last_probe_type"] = card["last_probe_type"]
    return card


def apply_assessment(
    state,
    assessment
):

    if not isinstance(
        assessment,
        dict
    ):
        return None

    # Phase A/A2: structured learner signal + gap plan (even if concept id is missing)
    apply_learner_signal(state, assessment)
    merge_gap_card_from_assessment(state, assessment)

    # Immediate correctness signal (pedagogy: feedback close to the error)
    verdict = str(assessment.get("verdict") or "").strip().lower()
    if verdict in ("incorrect", "wrong", "false"):
        active = state.get("active_session") or {}
        active["last_verdict"] = "incorrect"
        active["correct_streak"] = 0
        # Prefer misconception remediation next turn
        active["must_advance"] = False
        active["pending_verdict_feedback"] = True
        # Epistemic: under model_only, do not treat verdict alone as hard rejection
        ot = get_open_thread(active)
        gc = (ot or {}).get("gap_card") if ot else None
        if isinstance(gc, dict) and gc.get("status") == "model_only":
            active["soft_incorrect"] = True
    elif verdict in ("correct", "true", "ok", "partial"):
        active = state.get("active_session") or {}
        active["last_verdict"] = verdict if verdict != "ok" else "correct"
        # consecutive CLEAN corrects on the focus concept (partial resets): drives focus rotation
        active["correct_streak"] = (int(active.get("correct_streak") or 0) + 1
                                    if verdict in ("correct", "true", "ok") else 0)
        active["pending_verdict_feedback"] = False
        active["soft_incorrect"] = False
        if verdict in ("correct", "true", "ok"):
            # Progress BEFORE close — mark_gap_progress needs an open thread
            mark_gap_progress(active, "demonstrated")
            cur = get_open_thread(active)
            if cur:
                est = list(active.get("established_points") or [])
                # Prefer what the LEARNER showed (evidence / their words), not the
                # tutor's expected_answer key (that caused echo of tutor keys).
                evidence = str(assessment.get("evidence") or "").strip()
                tip = None
                if evidence and len(evidence) > 12:
                    tip = ("Learner showed: " + evidence)[:140]
                if not tip:
                    tip = ("Answered: " + str(cur.get("q") or "").strip()[:120])
                if tip and tip not in est:
                    est.append(tip)
                    active["established_points"] = est[-8:]
                banned = list(active.get("banned_questions") or [])
                if cur.get("q") and cur["q"] not in banned:
                    banned.append(str(cur["q"])[:240])
                    active["banned_questions"] = banned[-8:]
                # Clear reask counter for this fingerprint
                active["reask_count"] = 0
                cur["status"] = "closed"
                cur["closed_reason"] = "verdict_correct"
                cur["progress"] = "demonstrated"
                if isinstance(cur.get("gap_card"), dict):
                    cur["gap_card"]["progress"] = "demonstrated"
        elif verdict == "partial":
            mark_gap_progress(active, "partial_ok")

    raw_subject = assessment.get("subject", "general")
    raw_concept = assessment.get("concept")

    # Explicit null / invalid concept → do not touch concept database
    if raw_concept is None or not is_valid_id(raw_concept):
        return None

    subject_id = ensure_subject(state, raw_subject)
    concept_id = ensure_concept(state, subject_id, raw_concept)

    if not concept_id:
        return None

    concept = state["subjects"][subject_id]["concepts"][concept_id]

    # --------------------------------------------------------
    # Dimensions
    # --------------------------------------------------------

    dimensions = assessment.get(
        "dimensions",
        {}
    )

    if isinstance(
        dimensions,
        dict
    ):

        for dimension in DIMENSIONS:

            if dimension not in dimensions:
                continue

            value = dimensions[
                dimension
            ]

            concept[dimension] = (
                update_dimension(
                    concept.get(
                        dimension,
                        0.0
                    ),
                    value
                )
            )

    # --------------------------------------------------------
    # Misconceptions (named catalogue + free-form)
    # --------------------------------------------------------

    misconceptions = assessment.get(
        "misconceptions",
        []
    )

    if isinstance(
        misconceptions,
        list
    ):

        for item in misconceptions:

            if isinstance(
                item,
                str
            ):

                item = {
                    "description": item,
                    "severity": "unknown",
                    "status": "open",
                    "evidence": ""
                }

            if not isinstance(
                item,
                dict
            ):
                continue

            description = str(
                item.get(
                    "description",
                    ""
                )
            ).strip()

            # Optional catalogue id from model or fuzzy match
            raw_id = item.get("id") or item.get("misconception_id")
            cat = find_catalog_entry(
                entry_id=raw_id,
                description=description or None,
                subject_id=subject_id,
                concept_id=concept_id,
            )
            if cat:
                description = description or str(cat.get("label") or cat.get("id"))
                if not item.get("severity"):
                    item["severity"] = cat.get("severity", "medium")
                item["_catalog_id"] = cat.get("id")
                item["_remediation_hint"] = cat.get("remediation_hint")

            if not description:
                continue

            existing = None
            desc_norm = re.sub(r"\s+", " ", description.lower())
            cat_id = item.get("_catalog_id")

            for old in concept["misconceptions"]:
                if not isinstance(old, dict):
                    continue
                # Match by catalogue id first (strongest dedupe)
                if cat_id and old.get("id") == cat_id:
                    existing = old
                    break
                old_desc = str(old.get("description", "")).strip()
                old_norm = re.sub(r"\s+", " ", old_desc.lower())
                if old_norm == desc_norm:
                    existing = old
                    break
                t_new = set(re.findall(r"[a-z0-9à-ÿ]+", desc_norm))
                t_old = set(re.findall(r"[a-z0-9à-ÿ]+", old_norm))
                if t_new and t_old:
                    overlap = len(t_new & t_old) / max(len(t_new), len(t_old))
                    if overlap >= 0.6:
                        existing = old
                        break

            if existing:

                if "status" in item:
                    existing["status"] = item[
                        "status"
                    ]

                if "severity" in item:
                    existing["severity"] = item[
                        "severity"
                    ]

                if "evidence" in item:
                    existing["evidence"] = item[
                        "evidence"
                    ]
                if cat_id:
                    existing["id"] = cat_id
                if item.get("_remediation_hint") and not existing.get("remediation_hint"):
                    existing["remediation_hint"] = item["_remediation_hint"]

            else:

                concept[
                    "misconceptions"
                ].append({
                    "id": cat_id,
                    "description": description,
                    "severity": item.get(
                        "severity",
                        "medium"
                    ),
                    "status": item.get(
                        "status",
                        "open"
                    ),
                    "evidence": item.get(
                        "evidence",
                        ""
                    ),
                    "remediation_hint": item.get("_remediation_hint"),
                    "created_at": datetime.now().isoformat()
                })

    # --------------------------------------------------------
    # Evidence
    # --------------------------------------------------------

    evidence = assessment.get(
        "evidence"
    )

    if evidence:

        concept["evidence"].append({
            "date": datetime.now().isoformat(),
            "evidence": str(evidence)
        })

        concept["evidence"] = (
            concept["evidence"][-10:]
        )

    # --------------------------------------------------------
    # Practice / review
    # --------------------------------------------------------

    concept["last_practiced"] = (
        datetime.now().isoformat()
    )

    # FSRS is a SPACING model: grade a concept at most once per session, and never
    # on a turn whose correction was not confirmed (assessment["_skip_fsrs"]).
    _act = state.get("active_session") or {}
    _sess = str(_act.get("started_at") or "")
    _already = bool(_sess) and concept.get("fsrs_session") == _sess
    if not assessment.get("_skip_fsrs") and not _already:
        concept["review_count"] = (
            concept.get(
                "review_count",
                0
            ) + 1
        )
        concept["next_review"] = calculate_review_date(concept, assessment)
        if _sess:
            concept["fsrs_session"] = _sess

    _auto_resolve_misconceptions(concept, assessment, verdict=verdict)
    # Periodic hygiene (dedupe + age) after every scored turn
    hygiene_misconceptions(state)

    # --------------------------------------------------------
    # Prerequisites (optional LLM proposals)
    # --------------------------------------------------------
    prereqs = assessment.get("prerequisites")
    if prereqs:
        notes = apply_prerequisite_proposals(
            state, subject_id, concept_id, prereqs
        )
        if notes:
            state.setdefault("meta", {}).setdefault("taxonomy_events", []).append({
                "date": datetime.now().isoformat(),
                "type": "prerequisites",
                "notes": notes,
            })

    # --------------------------------------------------------
    # Auto-curate misconceptions (pending → catalog)
    # --------------------------------------------------------
    try:
        maybe_curate_misconceptions(state)
    except Exception:
        pass

    # --------------------------------------------------------
    # Session
    # --------------------------------------------------------

    activity = assessment.get(
        "activity"
    )

    if activity in ACTIVITIES:

        state[
            "active_session"
        ]["current_activity"] = activity
        pass  # mc_force_count set only on forced high-MC policy returns

    # Focus rotation is decided in Python (policy). The assessment still scores the concept the
    # learner just answered about, but it must not silently move the focus back for the next turn.
    if state["active_session"].pop("rotation_pending", False):
        pass
    else:
        state["active_session"]["current_concept_id"] = concept_id

    state[
        "active_session"
    ]["subject_id"] = subject_id

    rebuild_review_queue(
        state
    )

    # Prior-knowledge intake progress (per subject)
    active = state.get("active_session") or {}
    act = str((assessment or {}).get("activity") or active.get("current_activity") or "").upper()
    if act == "DIAGNOSTIC" or active.get("diagnostic_active"):
        sid_d = active.get("subject_id") or subject_id
        if sid_d:
            tick_subject_diagnostic(state, sid_d, assessment)

    return {
        "subject_id": subject_id,
        "concept_id": concept_id
    }


# ============================================================
# MODEL OUTPUT PARSING
# ============================================================

# extract_json_object → llm.py

# ============================================================
# MODEL COMMUNICATION
# ============================================================

# _normalize_think → llm.py

# _decode_json_string_prefix → llm.py

# extract_partial_response_field → llm.py

# extract_partial_routing_action → llm.py

# ask_model → llm.py

def extract_question_from_text(text):
    """Extract only the last interrogative sentence — not the whole tutor turn.

    Previously a single trailing '?' returned the entire paragraph, which bloated
    recent_questions and made anti-repeat match on shared filler words.
    """
    if not text:
        return None
    text = str(text).strip()
    # Split into sentences; take the last one that contains ?
    sentences = re.split(r"(?<=[.!?؟])\s+", text)
    for s in reversed(sentences):
        s = s.strip()
        if "?" in s or "？" in s or "؟" in s:
            # Drop leading acknowledgement clauses before the actual question
            # e.g. drop leading acknowledgement before the real question
            if ". " in s and s.rstrip().endswith("?"):
                parts = s.split(". ")
                for part in reversed(parts):
                    part = part.strip()
                    if "?" in part:
                        return part[:300]
            return s[:300]
    return None  # no question → do not register a fake "question"


def response_looks_like_echo_teach(response_text: str) -> bool:
    """Heuristic: tutor asserted content, then asked to restate that content.

    Used as a soft signal (must_advance next turn) — not a hard block.
    Domain-agnostic: content-token overlap between pre-question body and the
    final question. Also flags explicit "explain in one sentence why…" cues
    after a substantial body.
    """
    if not response_text or "?" not in str(response_text):
        return False
    text = str(response_text).strip()
    q = extract_question_from_text(text)
    if not q or len(q) < 12:
        return False
    # Body = everything before the final question sentence
    idx = text.rfind(q)
    body = text[:idx].strip() if idx > 0 else ""
    if len(body) < 40:
        return False

    q_low = q.lower()
    # Explicit restate cues after a lecture body
    restate_cues = (
        "in één zin",
        "in een zin",
        "in one sentence",
        "in your own words",
        "in eigen woorden",
        "kun je uitleggen waarom",
        "can you explain why",
        "waarom is dat",
        "waarom die",
    )
    if any(c in q_low for c in restate_cues) and len(body) >= 60:
        return True

    # Strip instruction words so overlap measures conceptual content only
    _q_meta = frozenset(
        "kun kunt kan kunnen zin één een uitleggen explain why waarom "
        "zeggen noemen beschrijf describe eigen woorden words sentence "
        "kort korte briefly".split()
    )

    def content_toks(s, extra_stop=frozenset()):
        raw = re.findall(r"[a-z0-9à-ÿ]{3,}", str(s).lower())
        return set(t for t in raw if t not in _SIM_STOP and t not in extra_stop)

    tb, tq = content_toks(body), content_toks(q, _q_meta)
    if not tb or not tq or len(tq) < 2:
        return False
    overlap = len(tb & tq) / max(len(tq), 1)
    # High overlap → question mostly recycles words from the preceding lecture
    return overlap >= 0.45


# Function / glue words that inflate token-overlap similarity in NL/EN
_SIM_STOP = frozenset(
    """
    the and for that with you your what which when where why how does do did
    is are was were will can could would should may might this these those
    from into onto about under over than then them they their there have has
    had been being not but also just only very more most some any each
    een het de van voor dat die dit deze met een een naar bij zijn was wordt
    worden kan kunt kunnen zou zullen wat welke wanneer waar waarom hoe als
    dan nog even nu wel niet of en of maar ook al eens iets iemand
    verantwoordelijk proces gebeurt laten kijken zeggen noemen precies juist goed
    """.split()
)


def questions_similar(a, b, threshold=0.62):
    """Token-overlap similarity for anti-repeat (Dutch/English).

    Ignores high-frequency glue words so unrelated questions do not match on
    'als/dan/een/wat'. Uses intersection / min(|a|,|b|) on content tokens.
    """
    if not a or not b:
        return False
    a, b = str(a).strip().lower(), str(b).strip().lower()
    if a == b:
        return True
    for x in ("?", "؟", "！", "!"):
        a = a.replace(x, " ")
        b = b.replace(x, " ")

    def content_toks(s):
        raw = re.findall(r"[a-z0-9à-ÿ]{3,}", s)
        return set(t for t in raw if t not in _SIM_STOP)

    ta, tb = content_toks(a), content_toks(b)
    if not ta or not tb:
        return False
    # Exact content overlap
    inter = len(ta & tb)
    if inter == 0:
        return False
    score = inter / min(len(ta), len(tb))
    return score >= threshold



def _ensure_open_threads(active):
    threads = active.get("open_threads")
    if not isinstance(threads, list):
        threads = []
        active["open_threads"] = threads
    return threads


def get_open_thread(active):
    """Most recent non-closed thread, or None."""
    for t in reversed(_ensure_open_threads(active)):
        if isinstance(t, dict) and t.get("status") in ("open", "scaffolded", "hinted"):
            return t
    return None


def close_open_threads_matching(active, question_text, reason="answered"):
    """Mark threads similar to question_text as closed."""
    if not question_text:
        return 0
    n = 0
    for t in _ensure_open_threads(active):
        if t.get("status") == "closed":
            continue
        if questions_similar(t.get("q") or "", question_text, threshold=0.45):
            t["status"] = "closed"
            t["closed_reason"] = reason
            n += 1
    return n


def push_or_bump_open_thread(active, question_text, activity=None, *, allow_new=True):
    """Register tutor question as open pedagogical gap.

    Pedagogy: at most ONE unresolved gap. While a gap is open/scaffolded,
    do NOT replace it with a different question (that abandons the learner).
    Only bump tries on the existing gap until it is closed (resolved / full teach).
    """
    if not question_text:
        return None
    threads = _ensure_open_threads(active)
    q = str(question_text).strip()[:280]
    cur = get_open_thread(active)
    if cur:
        same = questions_similar(cur.get("q") or "", q, threshold=0.45)
        if same:
            cur["tries"] = int(cur.get("tries") or 0) + 1
            if activity:
                cur["activity"] = activity
            return cur
        # Different wording from the model — still the same unresolved gap.
        # Keep original q so policy/prompt keep targeting it; bump tries.
        if not allow_new:
            cur["tries"] = int(cur.get("tries") or 0) + 1
            cur["status"] = "scaffolded"
            cur["last_alt_q"] = q[:200]
            if activity:
                cur["activity"] = activity
            return cur
        # Default: also lock — never supersede an open gap with a new question
        cur["tries"] = int(cur.get("tries") or 0) + 1
        cur["status"] = "scaffolded"
        cur["last_alt_q"] = q[:200]
        if activity:
            cur["activity"] = activity
        return cur
    # No open gap yet — start one
    max_n = 0
    for t in threads:
        tid = str(t.get("id") or "")
        if tid.startswith("t") and tid[1:].isdigit():
            max_n = max(max_n, int(tid[1:]))
    entry = {
        "id": f"t{max_n + 1}",
        "q": q,
        "status": "open",
        "tries": 1,
        "activity": activity or active.get("current_activity"),
    }
    threads.append(entry)
    active["open_threads"] = threads[-8:]
    return entry


def mark_thread_scaffolded(active):
    """Mark current open gap as scaffolded. Do NOT increment tries here —
    push_or_bump_open_thread already bumps once per tutor turn (avoid double-count)."""
    cur = get_open_thread(active)
    if cur:
        cur["status"] = "scaffolded"
    return cur


TUTOR_ASSERTED = "Tutor-asserted (unverified): "


def is_learner_point(x):
    """True only for points that record what the LEARNER demonstrated ("Learner showed: ...", "Answered: ...")."""
    return str(x or "").strip().lower().startswith(("learner showed", "answered:", "learner:"))


def update_session_memory(state, session_info, response_text):
    """
    Update working memory: session_thread, last_tutor_question, recent_questions,
    open_threads (pedagogical questions that must be closed, not abandoned).
    """
    active = state["active_session"]
    if not isinstance(session_info, dict):
        session_info = {}

    last_q = session_info.get("last_question") or session_info.get("last_tutor_question")
    if last_q:
        last_q = str(last_q).strip()[:300]
    else:
        last_q = extract_question_from_text(response_text)

    # Soft detect: explain-then-restate in the same reply → force advance next turn
    if response_text and response_looks_like_echo_teach(response_text):
        active["must_advance"] = True
        active["echo_teach_flag"] = True
        active["prefer_probe_type"] = "apply"

    if last_q:
        recent = list(active.get("recent_questions") or [])
        ot = get_open_thread(active)
        open_q = (ot.get("q") if ot else None) or ""
        similar_to_open = bool(open_q and questions_similar(last_q, open_q, threshold=0.4))
        is_repeat = any(questions_similar(last_q, prev, threshold=0.5) for prev in recent[-5:])
        stuck_turn = bool(
            active.get("_was_stuck_this_turn")
            or active.get("stuck_signal")
            or active.get("force_scaffold")
        )
        progress = (ot or {}).get("progress") if ot else None

        # Repeating a recent question is always pressure to advance — even if an
        # open_thread still points at the same wording (that was the loop bug).
        # Max ONE rephrase of the same fingerprint when not stuck; then advance.
        if is_repeat and not stuck_turn:
            active["must_advance"] = True
            active["repeat_streak"] = int(active.get("repeat_streak") or 0) + 1
            active["reask_count"] = int(active.get("reask_count") or 0) + 1
            if ot and progress in ("partial_ok", "demonstrated"):
                ot["status"] = "closed"
                ot["closed_reason"] = "repeat_after_demonstrated"
                mark_gap_progress(active, "closed")
            # Second identical ask → hard close of open gap
            if int(active.get("reask_count") or 0) >= 2 and ot and ot.get("status") != "closed":
                ot["status"] = "closed"
                ot["closed_reason"] = "max_reask"
                mark_gap_progress(active, "closed")
        elif is_repeat and stuck_turn and similar_to_open:
            # Intentional scaffold rephrase of the same stuck gap — allowed once
            active["repeat_streak"] = int(active.get("repeat_streak") or 0) + 1
            active["reask_count"] = int(active.get("reask_count") or 0) + 1
            if int(active.get("repeat_streak") or 0) >= 2:
                active["must_advance"] = True
        else:
            active["repeat_streak"] = 0
            if not is_repeat:
                active["reask_count"] = 0

        active["last_tutor_question"] = last_q
        if not recent or not questions_similar(recent[-1], last_q, threshold=0.5):
            recent.append(last_q)
        active["recent_questions"] = recent[-5:]

        # Register open gap only when not advancing past a demonstrated point
        stuck = bool(
            active.get("stuck_signal")
            or active.get("force_scaffold")
            or active.get("_was_stuck_this_turn")
        )
        if not (is_repeat and progress in ("partial_ok", "demonstrated", "closed")):
            push_or_bump_open_thread(
                active,
                last_q,
                activity=active.get("current_activity"),
                allow_new=not stuck,
            )

    # Pinned scenario premises (free text, learner's language). Set once per open thread.
    _prem = session_info.get("premises")
    if isinstance(_prem, list) and _prem:
        _ot = get_open_thread(active)
        if _ot is not None and not _ot.get("premises"):
            _ot["premises"] = [
                str(x).strip()[:200] for x in _prem if str(x).strip()
            ][:6]

    # LLM may signal thread closure
    closed = session_info.get("closed_thread") or session_info.get("close_thread")
    if closed:
        close_open_threads_matching(active, str(closed), reason="llm_closed")
    if session_info.get("thread_resolved") is True:
        cur = get_open_thread(active)
        if cur:
            cur["status"] = "closed"
            cur["closed_reason"] = "llm_resolved"

    # Sticky stuck flag is only for this turn's open-gap lock
    active.pop("_was_stuck_this_turn", None)

    thread = session_info.get("session_thread")
    if thread and str(thread).strip():
        active["session_thread"] = str(thread).strip()[:500]
        # Book-keeping: keep short "established" bullets for continuity block
        est = list(active.get("established_points") or [])
        # Prefer explicit model field if present
        for key in ("established", "established_point", "what_is_settled"):
            val = session_info.get(key)
            if val and str(val).strip():
                line = str(val).strip()[:160]
                if not is_learner_point(line):
                    line = (TUTOR_ASSERTED + line)[:180]      # the model's own claim, not a learner demonstration
                if line not in est:
                    est.append(line)
                break
        else:
            # Prefer explicit "Learner showed:" style; avoid stuffing tutor keys
            first = str(thread).strip().split(".")[0].strip()
            if first and len(first) > 24 and first.lower() not in (
                x.lower() for x in est
            ):
                low = first.lower()
                if any(
                    w in low
                    for w in (
                        "learner showed",
                        "learner:",
                        "established:",
                        "bewezen:",
                        "aangetoond",
                    )
                ):
                    pt = first[:160]
                    if not is_learner_point(pt):
                        pt = (TUTOR_ASSERTED + pt)[:180]       # "Established: ..." is the tutor's summary
                    est.append(pt)
        active["established_points"] = est[-8:]

    # If this turn's question matches a recent one, ban fingerprint for next turns
    if last_q:
        recent = list(active.get("recent_questions") or [])
        if any(questions_similar(last_q, prev, threshold=0.55) for prev in recent[:-1]):
            banned = list(active.get("banned_questions") or [])
            if last_q not in banned:
                banned.append(last_q[:240])
            active["banned_questions"] = banned[-8:]
            active["must_advance"] = True

    act = active.get("current_activity")
    prev = active.get("prev_activity")
    if act and act == prev:
        active["same_activity_streak"] = int(active.get("same_activity_streak") or 0) + 1
    else:
        active["same_activity_streak"] = 1
    active["prev_activity"] = act


def print_model_stats():
    """Show whether CoT ran and how long the call took."""
    s = {}  # prefer explicit stats from handle_turn result
    if not s:
        return
    think_req = s.get("think_requested")
    think_got = s.get("thinking_returned")
    chars = s.get("thinking_chars") or 0
    eval_n = s.get("eval_count") or 0
    prompt_n = s.get("prompt_eval_count") or 0
    secs = s.get("total_s")
    streamed = s.get("streamed")
    parts = [
        f"think={think_req}",
        f"cot={'yes' if think_got else 'no'}"
        + (f"({chars}c)" if chars else ""),
        f"out={eval_n}tok",
        f"in={prompt_n}tok",
    ]
    if s.get("ttft_s") is not None:
        parts.append(f"ttft={s['ttft_s']}s")
    if s.get("out_tok_per_s") is not None:
        parts.append(f"{s['out_tok_per_s']}tok/s")
    if streamed:
        parts.append("stream")
    if False:
        parts.append("json_retry")
    if secs is not None:
        parts.append(f"{secs}s")
    print(c("  [" + " | ".join(parts) + "]", GRAY))
    # Optional one-line component sizes from last build
    try:
        from metrics_lib import get_last_breakdown
        bd = get_last_breakdown()
        if bd and bd.get("components"):
            top = sorted(
                bd["components"],
                key=lambda x: -(x.get("tokens_est") or 0),
            )[:3]
            bits = [f"{x['name']}≈{x.get('tokens_est', 0)}" for x in top]
            est = bd.get("total_tokens_est")
            ph = bd.get("prefix_hash") or "-"
            print(c(
                f"  [ctx est≈{est} | prefix={ph} | top: {', '.join(bits)}]",
                GRAY,
            ))
    except Exception:
        pass


# JSON_REMINDER → llm.py


# ask_model_with_json_retry → llm.py

# ============================================================
# CONTEXT BUILDING
# ============================================================

def _concept_avg(concept):
    dims = [
        float(concept.get(k) or 0)
        for k in ("knowledge", "retrieval", "application", "explanation", "transfer")
    ]
    return round(sum(dims) / 5.0, 2)


def compact_subject_state(state, subject_id, focus=True):
    """
    Lean subject snapshot for the LLM.
    focus=True  → detail only current concept; others = title + avg score
    focus=False → light summary of all concepts (for status / overview)
    """
    subject = state["subjects"].get(subject_id)
    if not subject:
        return None

    active = state.get("active_session") or {}
    current_cid = active.get("current_concept_id")

    concepts_out = {}
    for cid, concept in (subject.get("concepts") or {}).items():
        is_current = (cid == current_cid) or (not current_cid and focus and len(concepts_out) == 0)

        if focus and current_cid and cid != current_cid:
            # Sibling concepts: minimal
            concepts_out[cid] = {
                "title": concept.get("title", cid),
                "avg": _concept_avg(concept),
                "current": False,
            }
            continue

        open_mc = []
        for m in concept.get("misconceptions") or []:
            if not isinstance(m, dict):
                continue
            if m.get("status", "open") != "open":
                continue
            entry = {
                "severity": m.get("severity", "medium"),
                "description": str(m.get("description", ""))[:80],
            }
            if m.get("id"):
                entry["id"] = m.get("id")
            open_mc.append(entry)
            if len(open_mc) >= 1:  # one open MC in prompt is enough
                break

        evidence = concept.get("evidence") or []
        last_ev = []
        for e in evidence[-1:]:
            if isinstance(e, dict):
                last_ev.append(str(e.get("evidence", ""))[:60])
            else:
                last_ev.append(str(e)[:60])

        prereq_out = []
        for edge in (concept.get("prerequisites") or [])[:5]:
            if isinstance(edge, str):
                prereq_out.append({"id": edge, "strength": "soft"})
            elif isinstance(edge, dict) and edge.get("id"):
                prereq_out.append({
                    "id": edge.get("id"),
                    "strength": edge.get("strength") or "soft",
                })

        concepts_out[cid] = {
            "title": concept.get("title", cid),
            "K": round(float(concept.get("knowledge") or 0), 2),
            "R": round(float(concept.get("retrieval") or 0), 2),
            "A": round(float(concept.get("application") or 0), 2),
            "E": round(float(concept.get("explanation") or 0), 2),
            "T": round(float(concept.get("transfer") or 0), 2),
            "open_misconceptions": open_mc,
            "recent_evidence": last_ev,
            "prerequisites": prereq_out,
            "current": bool(is_current),
        }

    return {
        "id": subject_id,
        "title": subject.get("title", subject_id),
        "goal": subject.get("goal"),
        "concepts": concepts_out,
    }


def subject_status_line(state, subject_id):
    """One-line status for overview questions."""
    subject = state["subjects"].get(subject_id) or {}
    concepts = subject.get("concepts") or {}
    if not concepts:
        return "nog geen concepten"
    # Prefer most recently practiced
    best = None
    best_time = ""
    for cid, c in concepts.items():
        lp = c.get("last_practiced") or ""
        if lp >= best_time:
            best_time = lp
            best = c
    title = (best or {}).get("title") or next(iter(concepts))
    open_n = 0
    for c in concepts.values():
        for m in c.get("misconceptions") or []:
            if isinstance(m, dict) and m.get("status", "open") == "open":
                open_n += 1
    extra = f", {open_n} open MC" if open_n else ""
    return f"laatst: {title}{extra}"


def build_system_message(base_prompt, state, mode="auto", policy=None):
    """
    mode:
      auto  — teach if session active, else meta
      teach — focus packet for current subject/concept
      meta  — subject index + one-line status (no deep concept dump)
    policy: optional dict from suggest_next_activity()
    """
    active = state["active_session"]
    if mode == "auto":
        mode = "teach" if active.get("active") and active.get("subject_id") else "meta"

    subject_id = active.get("subject_id")
    if policy is None:
        policy = suggest_next_activity(state) if mode == "teach" else {
            "activity": None, "concept_id": None, "subject_id": None,
            "reason": "meta mode", "force": False,
        }

    # --- subject index (always lean) ---
    subject_index = []
    for sid, sub in state.get("subjects", {}).items():
        subject_index.append({
            "id": sid,
            "title": sub.get("title", sid),
            "goal": (sub.get("goal") or "")[:80] or None,
            "status": subject_status_line(state, sid),
            "n_concepts": len(sub.get("concepts") or {}),
        })

    # --- working memory slice ---
    def _clip(s, n=180):
        s = str(s or "")
        return s if len(s) <= n else s[: n - 1] + "…"

    recent_q = (active.get("recent_questions") or [])[-3:]
    ot = get_open_thread(active)
    open_list = []
    for t in (_ensure_open_threads(active))[-3:]:
        if t.get("status") == "closed":
            continue
        item = {
            "q": _clip(t.get("q"), 140),
            "status": t.get("status"),
            "tries": int(t.get("tries") or 0),
        }
        gc = t.get("gap_card")
        if isinstance(gc, dict) and (gc.get("target") or gc.get("key")):
            item["gap_card"] = {
                "target": _clip(gc.get("target"), 120),
                "key": _clip(gc.get("key"), 120),
                "status": gc.get("status") or "model_only",
                "ladder0": _clip((gc.get("scaffold_ladder") or [None])[0], 100),
                "retracted": [_clip(x, 80) for x in (gc.get("retracted_claims") or [])[-2:]],
            }
        open_list.append(item)
    working = {
        "subject_id": subject_id,
        "concept_id": active.get("current_concept_id") or policy.get("concept_id"),
        "activity": active.get("current_activity"),
        "question_number": active.get("question_number"),
        "session_thread": _clip(active.get("session_thread"), 280),
        "last_tutor_question": _clip(active.get("last_tutor_question"), 200),
        "recent_questions": [_clip(q, 160) for q in recent_q],
        "open_threads": open_list,
        "just_resumed": bool(active.get("just_resumed")),
        "pending_goal": bool(active.get("pending_goal")),
        "diagnostic_active": bool(active.get("diagnostic_active")),
        "last_learner_signal": active.get("last_learner_signal"),
        "must_advance": bool(active.get("must_advance")),
        "repeat_streak": int(active.get("repeat_streak") or 0),
    }

    # open_thread_q must NOT always mirror the open gap — that locked the model into
    # re-asking the same dual-force question after the learner already answered.
    # Only pass it when policy explicitly scaffolds that gap (stuck / missing piece).
    _ot_progress = (ot or {}).get("progress") if ot else None
    _probe = policy.get("probe_type") or (ot or {}).get("last_probe_type")
    _explicit_otq = policy.get("open_thread_q")
    if policy.get("scaffold") and _explicit_otq and _ot_progress not in (
        "demonstrated",
        "closed",
    ):
        _otq = _clip(_explicit_otq, 160)
    elif policy.get("scaffold") and _probe in (None, "restate", "missing_piece") and _ot_progress not in (
        "demonstrated",
        "partial_ok",
        "closed",
    ):
        _otq = _clip((ot or {}).get("q"), 160) if ot else ""
    else:
        _otq = ""  # advance / apply / contrast / predict → no lock on old q

    orchestrator = {
        "preferred_activity": policy.get("activity"),
        "preferred_concept_id": policy.get("concept_id"),
        "reason": policy.get("reason"),
        "force": bool(policy.get("force")),
        "scaffold": bool(policy.get("scaffold")),
        "full_teach": bool(policy.get("full_teach")),
        "open_thread_q": _otq or None,
        "probe_type": _probe,
        "close_thread": bool(policy.get("close_thread")),
        "learner_signal": policy.get("learner_signal") or active.get("last_learner_signal"),
        "gap_progress": _ot_progress,
        "gap_status": (
            ((ot or {}).get("gap_card") or {}).get("status")
            if isinstance((ot or {}).get("gap_card"), dict)
            else None
        ),
    }

    focus_cid = working.get("concept_id")
    mc_catalog = catalog_prompt_slice(subject_id, focus_cid, max_entries=4) if mode == "teach" else []

    if mode == "teach" and subject_id:
        state_context = {
            "mode": "teach",
            "working_memory": working,
            "orchestrator": orchestrator,
            "focus_subject": compact_subject_state(state, subject_id, focus=True),
            "misconception_catalog": mc_catalog,
            "available_subjects": [
                {"id": s["id"], "title": s["title"]} for s in subject_index
            ],
        }
    else:
        state_context = {
            "mode": "meta",
            "working_memory": working,
            "orchestrator": orchestrator,
            "available_subjects": subject_index,
            "due_reviews": (state.get("review_queue") or [])[:5],
        }

    state_json = json.dumps(
        state_context,
        ensure_ascii=False,
        separators=(",", ":")
    )

    resume_hint = ""
    if active.get("just_resumed"):
        resume_hint = """
============================================================
SESSION JUST RESUMED — RETRIEVAL FIRST
============================================================
FIRST response: one short retrieval question (use resume_instruction
if learner-facing). activity=RETRIEVAL. No new material yet.
"""

    anti_repeat = """
============================================================
ANTI-REPEAT & SESSION THREAD (CRITICAL)
============================================================
- NEVER ask a question that is substantially the same as
  working_memory.last_tutor_question or any in recent_questions.
- If the learner already answered that point, ADVANCE:
  application, contrast, transfer, or a short factual scaffold —
  do not re-quiz the same fact.
- session.session_thread MUST be updated every turn:
  2–4 short sentences: what is established + what is still open.
- session.last_question = the exact question you just asked the learner.
"""

    policy_hint = """
============================================================
ORCHESTRATOR (Python policy — follow unless clearly wrong)
============================================================
A deterministic policy chose the preferred next activity from learner state.
- If orchestrator.force is true: you MUST use preferred_activity this turn.
- If preferred_activity is set and force is false: prefer it unless the
  learner's latest message clearly requires a different move.
- If orchestrator.full_teach is true (REVEAL): give ≤3 short sentences that
  answer the open point (use their words if possible). Then ONE question that
  APPLIES that fact to a NEW concrete case (apply/contrast/predict).
  FORBIDDEN: end with "explain in one sentence why [the fact you just stated]".
  Set session.thread_resolved=true after the reveal. The check must force
  construction, not paraphrase of your sentences.
- If orchestrator.scaffold is true (ELICIT): start from THEIR last words.
  Ask a hinge question that makes THEM supply the missing idea. You may add
  at most ONE short clue that does NOT contain the answer. FORBIDDEN: lecture
  the mechanism and then ask them to restate it. Never dump the full answer
  on first "geen idee".
- If orchestrator.open_thread_q is set AND preferred probe is restate/missing_piece:
  simplify that same gap only. If open_thread_q is null/empty: do NOT recycle an
  old gap question — advance with apply/contrast/predict on a NEW angle.
- If orchestrator.probe_type is apply|contrast|predict: FORBIDDEN to re-ask a
  question substantially in working_memory.recent_questions. FORBIDDEN: restate.
- If the learner just asked their OWN insightful question ("wait, so…?", "but
  then how…?"): RECOGNISE — answer that thread; park the previous open gap;
  do not force the old quiz back this turn.
- If orchestrator.close_thread is true: fully close the gap this turn.
- When the learner asks what YOUR previous QUESTION means ("ik snap je vraag niet",
  "wat bedoel je met die vraag"): start with "Ik bedoel met die vraag: …"
  Only then. NEVER open a normal teaching turn with "Ik bedoel:".
  NEVER say "Je bedoelt:" when clarifying your own question.
  If they ask to slow down or unpack symbols/formulas, do NOT say "Ik bedoel".
  Just teach: name each symbol, one short sentence each, then one easy check.
- Set assessment.activity to the activity you actually used.
- Stay on preferred_concept_id when set.
- Never ask a pure TRANSFER/analogy question two turns in a row.
"""

    catalog_hint = """
============================================================
NAMED MISCONCEPTIONS (prefer catalogue ids)
============================================================
If misconception_catalog is non-empty and the learner's answer matches an entry,
set misconceptions[].id to that catalogue id and reuse its label/severity.
Do NOT force a match — omit id if none fits (abstain).
Free-form description is still allowed when no catalogue entry fits.
When probing a known open MC, prefer the remediation_hint as guidance for
your question — do not lecture the full correct answer.
"""

    static_rules = """
============================================================
IMPORTANT TUTOR RULES
============================================================

You are operating inside a Python tutor application.

Python owns persistent state.

You are responsible for:
- pedagogical reasoning
- choosing the next useful learning activity
- asking good Socratic questions
- assessing the learner based on evidence

Python is responsible for:
- validation
- persistence
- score updates
- scheduling
- session management

Do NOT assume that a long answer means mastery.

Evaluate reasoning, not verbosity.

Do not invent learner history.

If evidence is insufficient, use conservative assessment values.

The learner may freely switch subjects.

Do not impose chapters or a fixed curriculum.

Prioritize:
1. due reviews
2. misconceptions
3. weak dimensions
4. retrieval
5. application
6. transfer
7. new concepts

Do not automatically explain everything.

Prefer making the learner retrieve, reason and apply.

IMMEDIATE FEEDBACK (critical):
- If the learner stated something factually wrong, the FIRST sentence of
  response MUST clearly say it is incorrect (one short clause), then ask a
  Socratic question that repairs that specific error.
- Do not leave the learner unsure whether their last claim was right or wrong.
- Correct facts close in time to the error; then rebuild the right reasoning.

WHEN THE LEARNER IS STUCK (says "geen idee", "onduidelijk", "wat bedoel je"):
- Do NOT repeat the same abstract question unchanged.
- First stuck turn (ELICIT): L1–L2 hinge from THEIR words + ONE simpler question.
  Do **not** hand over the full mechanism.
- After repeated fails (or explicit "leg uit"): REVEAL ≤3 sentences of fact, then
  ONE apply/contrast/predict on a NEW case — never "restate what I just said".
- If they ask what you meant by a question, answer that meta-question plainly
  in one sentence, then continue — never refuse to clarify.

BUILD ON THE LEARNER (critical — insight, not echo):
- Always start from what THEY just said. Quote or paraphrase their words.
- If they are 70% right: name what is right, then a hinge that makes THEM
  supply the missing piece — do not replace their reasoning with a lecture.
- If THEY form an insight ("wait, so…", "aaah…"): confirm and FOLLOW that thread;
  park the old quiz; do not shove your prior question back.
- Never re-ask the identical conceptual question after a partial/correct answer.
- Clarifying YOUR own question only: "Ik bedoel met die vraag: …".
  Never open a formula/symbol explanation with "Ik bedoel".
  Never "Je bedoelt:" when they are confused about what you asked.

EXPLAIN-THEN-RESTATE IS FORBIDDEN:
- Never write a fact/mechanism and end with "can you explain in one sentence why…"
  about that same fact. That is echo, not learning.
- After any reveal: the follow-up must force APPLY / CONTRAST / PREDICT on a case
  the learner has not yet solved.
- Content words of your final question must NOT mostly repeat the sentences
  you just asserted in the same reply.

OPEN THREADS:
- Finish open points; do not loop the identical quiz endlessly.
- Escalate: elicit → richer hinge → REVEAL only after several failed tries
  or explicit "explain fully".
- At most ONE rephrase of the same gap question; then either reveal or advance.
- Side questions from the learner: answer them; do not auto-return to a parked
  quiz the same turn.
- Set session.thread_resolved=true when the gap is closed.

NEVER:
- Keep the learner "in the dark" while fishing for a textbook phrase.
- Repeat the same question after "geen idee" without adding substance.
- Treat a near-correct answer as failure.
- Quiz the learner on a paraphrase of your own last paragraph.

BREADTH BEFORE DEPTH:
- Consolidate the current concept (retrieve + explain in own words + one
  application) before introducing a new named concept or jumping far ahead.
- If the learner still has open confusion on A, deepen A1/A2 — do not skip to B/C.
- Respect explicit learner goals (e.g. "no unit conversion") — drop that thread.

FACTUAL ACCURACY & ANALOGIES (critical — many learners trust the tutor):
- Prefer a short correct mechanism over a catchy analogy.
- NEVER invent an analogy that misrepresents the mechanism.
- If you use an analogy, in the SAME turn state its limit in one clause.
- When unsure of a detail (masses, charges, counts, energies): stay qualitative
  or ask — do **not** bluff a comparative fact.
- LEARNER CORRECTION: if they say you are wrong and state a fact, check carefully.
  If they are right, concede in the first sentence and continue from the truth.
  Never double-down on a false claim after a correct learner correction.

ONE NEW TERM PER TURN:
- Introduce at most ONE new technical name per response (any domain: jargon,
  symbol, named law, named component). Define it in plain language first.
- Do NOT dump a chain of new terms in one turn (A → B → C → D).
- If the learner says "go slow", "nieuwe concepten", "wtf", "te snel",
  "too fast", "ralentis": stop introducing names; define only the single
  term they asked about; one short check after.

NEW CONCEPT GATE:
- When the learner says a topic is new ("geen idee", "nieuw concept"),
  teach the role/why first (1–2 sentences), then mechanism in the next turn —
  not both at once with jargon.
"""

    output_schema = """
============================================================
REQUIRED OUTPUT
============================================================

Return ONLY valid JSON.

No markdown.
No ```json fences.
No text before or after the JSON.

Exact structure (routing FIRST):

{
  "routing": {
    "action": "continue",
    "subject_id": null,
    "proposed_title": null,
    "taxonomy": {
      "parent_id": null,
      "related_ids": [],
      "add_aliases": [],
      "concept_id": null,
      "concept_aliases": []
    }
  },
  "response": "Message shown to learner (empty for list_subjects/switch/new_subject).",
  "assessment": {
    "subject": "subject_id",
    "concept": "concept_id or null",
    "activity": "RETRIEVAL",
    "verdict": "correct | partial | incorrect | null",
    "learner_signal": "correct | partial | stuck | challenges_tutor | confused_by_tutor",
    "dimensions": {
      "knowledge": null,
      "retrieval": null,
      "application": null,
      "explanation": null,
      "transfer": null
    },
    "misconceptions": [],
    "evidence": "Concrete evidence from latest learner answer.",
    "gap_card": {
      "target": "One-gap learning goal (short).",
      "key": "Core insight ≤2 short sentences (proposal; status stays model_only).",
      "expected_answer": "What a good answer expresses (short).",
      "scaffold_ladder": ["hint step 1", "hint step 2"],
      "status": "model_only",
      "retracted_claims": []
    }
  },

  "session": {
    "continue": true,
    "resume_instruction": "Learner-facing reconstruction question.",
    "session_thread": "Established: ... Open: ...",
    "last_question": "The exact question you just asked the learner.",
    "premises": ["only when you pose a hypothetical: the givens of that setup, short, learner's language"],
    "thread_resolved": false,
    "closed_thread": null
  }
}

learner_signal (required when teaching): classify the *learner's last message*:
- correct — substantially got the open point
- partial — some right pieces, gap still open
- stuck — cannot progress / does not know
- challenges_tutor — disputes a tutor claim or asks if the tutor is wrong
- confused_by_tutor — says the tutor's question/explanation is confusing

gap_card: optional learning *plan* for the open gap (not a truth certificate).
Always leave status as "model_only" unless Python/verifier changed it.
Do not invent source URLs. On challenges_tutor, put withdrawn wrong claims in retracted_claims.

routing.action: continue | switch | new_subject | list_subjects | clarify
- switch: subject_id must be an existing id; response MUST be ""
- new_subject: proposed_title short; response MUST be ""
- list_subjects: response MUST be "" (Python prints the list)
- clarify: ask which subject in response
- continue: normal teaching; response is the only learner-facing text
- taxonomy (optional): parent_id, related_ids, add_aliases — only when clearly useful

session.session_thread: 2–4 sentences on what is established and still open.
session.last_question: the question in this turn's response (anti-repeat).

Assessment dimensions must be either null or numbers between 0.0 and 1.0.
Only assess dimensions with evidence this turn.
A misconception must be supported by evidence.
One main question at a time.
Do not mention this JSON protocol to the learner.
"""

    # Dynamic continuity block — positive "established" + short ban fingerprints
    # (Claude: do NOT paste full banned questions; that made the model copy them.)
    ot_now = get_open_thread(active)
    ot_progress = (ot_now or {}).get("progress") if ot_now else None
    established = [x for x in (active.get("established_points") or []) if is_learner_point(x)][-5:]
    est_lines = [f"- {str(x)[:120]}" for x in established if x]
    # Fingerprints only (≤12 words), not full paragraphs
    def _fp(q):
        words = re.findall(r"[a-z0-9à-ÿ]{3,}", str(q).lower())
        words = [w for w in words if w not in _SIM_STOP][:10]
        return " ".join(words) if words else ""

    ban_fps = []
    for q in (working.get("recent_questions") or [])[-4:]:
        fp = _fp(q)
        if fp and fp not in ban_fps:
            ban_fps.append(fp)
    for q in (active.get("banned_questions") or [])[-6:]:
        fp = _fp(q)
        if fp and fp not in ban_fps:
            ban_fps.append(fp)
    # ADVANCE only when this turn actually needs a new angle — NOT merely because
    # banned_questions is non-empty from earlier in the session (that forced
    # permanent "move on" pressure even on genuine clarification questions).
    force_new_angle = bool(
        working.get("must_advance")
        or int(active.get("repeat_streak") or 0) >= 1
        or ot_progress in ("partial_ok", "demonstrated", "closed")
        or int(active.get("reask_count") or 0) >= 1
    )
    # Stuck scaffold on a still-open gap: no "new angle" pressure
    if (
        ot_now
        and policy
        and policy.get("scaffold")
        and ot_progress not in ("partial_ok", "demonstrated", "closed")
        and not policy.get("full_teach")
    ):
        force_new_angle = False
    # Learner asked for a definition / mechanism they never had → REVEAL, not ADVANCE
    if policy and policy.get("full_teach") and ot_progress not in ("demonstrated", "closed"):
        force_new_angle = False

    avoid_block = ""
    _prem_now = (ot_now or {}).get("premises") if ot_now else None
    if est_lines or ban_fps or force_new_angle or _prem_now:
        parts_ab = [
            "\n============================================================",
            "CONTINUITY (Python — follow)",
            "============================================================",
        ]
        if _prem_now:
            parts_ab.append(
                "PREMISES you set for the open question (stay consistent with them; "
                "never swap them silently):"
            )
            parts_ab.extend(f"- {x}" for x in _prem_now)
        if est_lines:
            parts_ab.append(
                "Already shown by the LEARNER (do not re-test the same way; "
                "these are their demonstrated points, not your keys):"
            )
            parts_ab.extend(est_lines)
        if ban_fps:
            parts_ab.append(
                "Do not ask a question whose content matches these fingerprints "
                "(a paraphrase of the same check is also forbidden):"
            )
            for fp in ban_fps[-5:]:
                parts_ab.append(f"- ({fp})")
        if force_new_angle:
            parts_ab.append(
                "ADVANCE: next question must use apply, contrast, or predict "
                "in a NEW situation. "
                "FORBIDDEN: assert a fact and then ask the learner to restate it. "
                "FORBIDDEN: any question matching the fingerprints above."
            )
        elif ot_now and policy and policy.get("scaffold") and policy.get("open_thread_q"):
            parts_ab.append(
                "ELICIT / scaffold: hinge question from what the LEARNER said. "
                "Do NOT dump the mechanism then quiz the dump. "
                "One clue max; the learner must still construct the insight."
            )
        if policy and policy.get("full_teach"):
            parts_ab.append(
                "REVEAL mode: ≤3 short sentences of necessary fact, then ONE apply/"
                "contrast/predict question on a NEW concrete case — NEVER "
                "\"in one sentence explain why [what you just said]\"."
            )
        avoid_block = "\n".join(parts_ab) + "\n"

    state_block = f"""============================================================
CURRENT LEARNER STATE ({mode})
============================================================

{state_json}
"""

    # --- Prefix cache strategy ---
    # FIXED first (byte-stable across turns when system_prompt.md unchanged):
    #   base_prompt → static_rules → output_schema → anti_repeat → policy_hint → catalog_hint
    # DYNAMIC last (changes every turn):
    #   state_context → resume_hint → avoid_block
    # Ollama can then reuse KV for the long fixed prefix when only state changes.
    parts = {
        "base_prompt": base_prompt or "",
        "static_rules": static_rules,
        "output_schema": output_schema,
        "anti_repeat": anti_repeat or "",
        "policy_hint": policy_hint or "",
        "catalog_hint": catalog_hint or "",
        "state_context": state_block,
        "resume_hint": resume_hint or "",
        "avoid_recent_questions": avoid_block,
    }

    fixed_prefix = "".join([
        parts["base_prompt"],
        "\n\n",
        parts["static_rules"],
        parts["output_schema"],
        parts["anti_repeat"],
        parts["policy_hint"],
        parts["catalog_hint"],
    ])
    dynamic_suffix = "".join([
        parts["state_context"],
        parts["resume_hint"],
        parts["avoid_recent_questions"],
    ])
    system_message = fixed_prefix + dynamic_suffix

    # Stash for metrics (no full text in logs — sizes only)
    try:
        from metrics_lib import build_breakdown_from_parts, prompt_hash, set_last_breakdown
        bd = build_breakdown_from_parts(parts, conversation=None)
        bd["mode"] = mode
        bd["prefix_hash"] = prompt_hash(fixed_prefix)
        bd["prefix_chars"] = len(fixed_prefix)
        bd["dynamic_chars"] = len(dynamic_suffix)
        bd["_parts"] = parts
        set_last_breakdown(bd)
    except Exception:
        pass

    return system_message


def build_messages(base_prompt, state, conversation, policy=None):
    system_message = build_system_message(
        base_prompt,
        state,
        policy=policy,
    )
    # Prefer messages after the last session-boundary marker so topic switches
    # do not leak prior-subject dialogue into the model context (UI keeps full log).
    raw = list(conversation or [])
    boundary = "[session boundary"
    cut = 0
    for i, m in enumerate(raw):
        if isinstance(m, dict) and boundary in str(m.get("content") or ""):
            cut = i + 1
    hist = [m for m in raw[cut:] if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    hist = hist[-MAX_CONVERSATION_MESSAGES:]
    try:
        from metrics_lib import (
            build_breakdown_from_parts,
            estimate_tokens,
            get_last_breakdown,
            prompt_hash,
            set_last_breakdown,
        )
        prev = get_last_breakdown() or {}
        parts = prev.pop("_parts", None) or {"system_message": system_message}
        if parts and "system_message" not in parts and "base_prompt" in parts:
            bd = build_breakdown_from_parts(parts, conversation=hist)
        else:
            bd = build_breakdown_from_parts({"system_message": system_message}, conversation=hist)
        bd["mode"] = prev.get("mode")
        bd["system_hash"] = prompt_hash(system_message)
        bd["system_chars"] = len(system_message)
        bd["system_tokens_est"] = estimate_tokens(system_message)
        if prev.get("prefix_hash"):
            bd["prefix_hash"] = prev["prefix_hash"]
            bd["prefix_chars"] = prev.get("prefix_chars")
            bd["dynamic_chars"] = prev.get("dynamic_chars")
        set_last_breakdown(bd)
    except Exception:
        pass
    return [
        {"role": "system", "content": system_message},
        *hist,
    ]


def print_policy(policy):
    """One-line log of deterministic activity choice."""
    if not policy:
        return
    act = policy.get("activity") or "FREE"
    reason = policy.get("reason") or ""
    force = "force" if policy.get("force") else "soft"
    cid = policy.get("concept_id") or "-"
    print(c(f"  [policy] activity={act} ({force}) concept={cid} | {reason}", GRAY))


# ============================================================
# SESSION MANAGEMENT
# ============================================================

def get_last_resume_for_subject(state, subject_id):
    """Best learner-facing question to continue for this subject.

    Priority:
      1. Open pedagogical thread still unanswered (open_threads)
      2. last_tutor_question / resume_instruction on active session if same subject
      3. Last history.resume_instruction for this subject
    """
    active = state.get("active_session") or {}
    if active.get("subject_id") == subject_id:
        for t in reversed(active.get("open_threads") or []):
            if not isinstance(t, dict):
                continue
            if t.get("status") in ("open", "scaffolded", "hinted"):
                q = (t.get("q") or "").strip()
                if q and is_learner_facing_resume(q):
                    return q
        for key in ("last_tutor_question", "resume_instruction"):
            q = (active.get(key) or "").strip()
            if q and is_learner_facing_resume(q):
                return q

    for h in reversed(state.get("history") or []):
        if not isinstance(h, dict):
            continue
        if h.get("subject_id") == subject_id and h.get("resume_instruction"):
            q = str(h.get("resume_instruction") or "").strip()
            if q:
                return q
    return None




def get_recent_concepts(state, subject_id, limit=3):
    """Return list of (concept_id, title) sorted by last_practiced desc."""
    subject = state.get("subjects", {}).get(subject_id, {})
    concepts = subject.get("concepts", {})
    items = []
    for cid, cpt in concepts.items():
        items.append((
            cid,
            cpt.get("title", cid),
            cpt.get("last_practiced") or ""
        ))
    items.sort(key=lambda x: x[2], reverse=True)
    return [(cid, title) for cid, title, _ in items[:limit]]


def is_learner_facing_resume(text):
    """Heuristic: reject internal notes and garbled model output."""
    if not text or not isinstance(text, str):
        return False
    t = text.strip().lower()
    if len(t) < 15:
        return False
    bad_starts = (
        "we moeten", "we bespreken", "vraag naar", "next:",
        "bespreek", "verder uitdiepen", "the next", "continue with"
    )
    for b in bad_starts:
        if t.startswith(b):
            return False
    # Garbled / non-physical phrases sometimes hallucinated into resumes
    garbage = (
        "strakke energie", "technische hapering", "technisch probleem",
        "system error", "n/a (user"
    )
    for g in garbage:
        if g in t:
            return False
    # Must look like a question or reconstruction prompt for the learner
    if "?" in text or t.startswith(("kun je", "leg ", "wat ", "how ", "can you", "explain")):
        return True
    return len(t) >= 40  # long instructional prompt without ? still ok


def make_fallback_resume(state, subject_id):
    """Generate a simple learner-facing resume question from state."""
    concepts = get_recent_concepts(state, subject_id, limit=2)
    if concepts:
        names = " en ".join(title for _, title in concepts)
        return (
            f"We waren bezig met {names}. "
            f"Kun je in eigen woorden reconstrueren wat je daarover begreep?"
        )
    subject = state.get("subjects", {}).get(subject_id, {})
    title = subject.get("title", subject_id)
    return (
        f"We pakken {title} weer op. "
        f"Wat weet je nog van de vorige keer?"
    )


def show_resume_banner(state, subject_id):
    """
    Print a learner-facing resume block:
    - subject + goal
    - recent concepts
    - reconstruction question
    """
    subject = state.get("subjects", {}).get(subject_id, {})
    title = subject.get("title", subject_id)
    goal = subject.get("goal")
    concepts = get_recent_concepts(state, subject_id, limit=3)

    resume = get_last_resume_for_subject(state, subject_id)
    if not is_learner_facing_resume(resume):
        resume = make_fallback_resume(state, subject_id)

    print()
    print(c(f"Hervat: {title}", BOLD + GREEN))
    if goal:
        print(f"Leerdoel : {goal[:100]}{'...' if len(str(goal)) > 100 else ''}")
    if concepts:
        names = ", ".join(f"{t}" for _, t in concepts)
        print(f"Recent   : {names}")
    print()
    print(c("Eerst even ophalen:", YELLOW))
    print(resume)
    print()

    # Single question on resume — store for anti-repeat / continuity
    active = state.get("active_session") or {}
    if resume:
        active["last_tutor_question"] = str(resume).strip()[:300]
        active["resume_instruction"] = str(resume).strip()
        recent = list(active.get("recent_questions") or [])
        if not recent or recent[-1] != active["last_tutor_question"]:
            recent.append(active["last_tutor_question"])
        active["recent_questions"] = recent[-5:]



def get_subject_diagnostic(state, subject_id):
    """Per-subject prior-knowledge intake status (domain-agnostic)."""
    sub = (state.get("subjects") or {}).get(subject_id) or {}
    d = sub.get("diagnostic")
    if not isinstance(d, dict):
        d = {}
    return {
        "status": d.get("status") or "needed",  # needed | in_progress | done
        "turns": int(d.get("turns") or 0),
        "max_turns": int(d.get("max_turns") or 3),
        "level_estimate": d.get("level_estimate"),  # novice | emerging | solid | None
        "notes": (d.get("notes") or "")[:400],
    }


def subject_needs_diagnostic(state, subject_id) -> bool:
    """True only for a fresh subject still in intake — not for ongoing teaching.

    - status done → False
    - status in_progress → True (finish the 2–3 probes)
    - status needed / missing → True only if the subject has no concepts yet
      (eval fixtures and resumed subjects with mastery skip intake)
    """
    if not subject_id or subject_id not in (state.get("subjects") or {}):
        return False
    sub = state["subjects"][subject_id]
    if not isinstance(sub, dict):
        return False
    d = get_subject_diagnostic(state, subject_id)
    st = d.get("status") or "needed"
    if st == "done":
        return False
    if st == "in_progress":
        return True
    # needed: only brand-new subjects (no concepts yet)
    concepts = sub.get("concepts") or {}
    if concepts:
        # Legacy / eval / already-taught subject without diagnostic marker
        sub["diagnostic"] = {
            "status": "done",
            "turns": int(d.get("turns") or 0),
            "max_turns": int(d.get("max_turns") or 3),
            "level_estimate": d.get("level_estimate") or "emerging",
            "notes": (d.get("notes") or "auto: has concepts")[:400],
        }
        return False
    return True


def begin_subject_diagnostic(state, subject_id):
    """Mark intake in progress after goal is known."""
    sub = (state.get("subjects") or {}).get(subject_id)
    if not isinstance(sub, dict):
        return
    d = get_subject_diagnostic(state, subject_id)
    if d["status"] == "done":
        active = state.get("active_session") or {}
        if active.get("subject_id") == subject_id:
            active["diagnostic_active"] = False
        return
    sub["diagnostic"] = {
        "status": "in_progress",
        "turns": int(d.get("turns") or 0),
        "max_turns": int(d.get("max_turns") or 3),
        "level_estimate": d.get("level_estimate"),
        "notes": d.get("notes") or "",
    }
    active = state.get("active_session") or {}
    active["current_activity"] = "DIAGNOSTIC"
    active["diagnostic_active"] = True


def tick_subject_diagnostic(state, subject_id, assessment=None):
    """
    After a diagnostic turn: count progress; finish when enough signal or max turns.
    Level estimate may come from assessment.level_estimate or mastery heuristic.
    """
    sub = (state.get("subjects") or {}).get(subject_id)
    if not isinstance(sub, dict):
        return
    d = get_subject_diagnostic(state, subject_id)
    if d["status"] == "done":
        return
    turns = int(d.get("turns") or 0) + 1
    max_t = int(d.get("max_turns") or 3)
    level = d.get("level_estimate")
    notes = d.get("notes") or ""

    if isinstance(assessment, dict):
        le = str(assessment.get("level_estimate") or "").strip().lower()
        if le in ("novice", "emerging", "solid"):
            level = le
        n = assessment.get("diagnostic_notes") or assessment.get("evidence")
        if isinstance(n, str) and n.strip():
            notes = (notes + " | " + n.strip()).strip(" |")[:400]
        # Heuristic from dimensions if model omitted level
        if not level:
            dims = assessment.get("dimensions") or {}
            try:
                vals = [float(dims.get(k, 0) or 0) for k in (
                    "knowledge", "retrieval", "application", "explanation", "transfer"
                )]
                avg = sum(vals) / max(len(vals), 1)
                if avg < 0.25:
                    level = "novice"
                elif avg < 0.55:
                    level = "emerging"
                else:
                    level = "solid"
            except (TypeError, ValueError):
                pass
        done_flag = assessment.get("diagnostic_complete")
        if done_flag is True or str(done_flag).lower() in ("true", "yes", "1"):
            turns = max(turns, max_t)

    status = "in_progress"
    if turns >= max_t or level:
        # Finish after max turns, or earlier if we have a level and at least 2 turns
        if turns >= max_t or (level and turns >= 2):
            status = "done"
            if not level:
                level = "emerging"  # safe middle default

    sub["diagnostic"] = {
        "status": status,
        "turns": turns,
        "max_turns": max_t,
        "level_estimate": level,
        "notes": notes[:400],
    }
    active = state.get("active_session") or {}
    if status == "done":
        active["diagnostic_active"] = False
        active["current_activity"] = None  # policy picks teaching next
        active["just_resumed"] = False
    else:
        active["diagnostic_active"] = True
        active["current_activity"] = "DIAGNOSTIC"


def start_session(state, subject_id=None, pending_goal=False, is_resume=False, user_id=None):

    now = datetime.now().isoformat()

    # Carry over last concept / activity / resume / thread when resuming
    prev_concept = None
    prev_activity = None
    prev_resume = None
    prev_thread = None
    if is_resume and subject_id:
        for h in reversed(state.get("history", [])):
            if h.get("subject_id") == subject_id:
                prev_concept = h.get("concept_id")
                prev_resume = h.get("resume_instruction")
                break
        old = state.get("active_session", {})
        if old.get("subject_id") == subject_id:
            prev_concept = old.get("current_concept_id") or prev_concept
            prev_activity = old.get("current_activity")
            prev_resume = old.get("resume_instruction") or prev_resume
            prev_thread = old.get("session_thread")

    # Prefer the best open question for this subject (not only history tail)
    if is_resume and subject_id:
        better = get_last_resume_for_subject(state, subject_id)
        if better:
            prev_resume = better

    open_threads = []
    if is_resume and prev_resume:
        open_threads = [{
            "id": "t_resume",
            "q": str(prev_resume).strip()[:280],
            "status": "open",
            "tries": 1,
            "activity": "RETRIEVAL",
        }]

    state["active_session"] = {
        "active": True,
        "subject_id": subject_id,
        "started_at": now,
        "last_activity": now,
        "question_number": 0,
        "hint_count": 0,
        "current_concept_id": prev_concept if is_resume else None,
        "current_activity": "RETRIEVAL" if is_resume else None,
        "resume_instruction": prev_resume if is_resume else None,
        "pending_goal": pending_goal,
        "just_resumed": bool(is_resume),
        "session_thread": prev_thread if is_resume else None,
        "last_tutor_question": prev_resume if is_resume else None,
        "recent_questions": (
            [prev_resume] if (is_resume and prev_resume) else []
        ),
        "open_threads": open_threads,
        "diagnostic_active": False,
    }

    # New subject (not resume): intake still needed after goal
    if subject_id and not is_resume and subject_needs_diagnostic(state, subject_id):
        if not pending_goal:
            begin_subject_diagnostic(state, subject_id)
        # if pending_goal, diagnostic starts after goal is collected
    elif subject_id and is_resume and subject_needs_diagnostic(state, subject_id):
        # Mid-intake resume (e.g. UI aligned to subject thread)
        d = get_subject_diagnostic(state, subject_id)
        if d.get("status") == "in_progress" and not pending_goal:
            begin_subject_diagnostic(state, subject_id)
        elif d.get("status") == "needed" and not pending_goal:
            begin_subject_diagnostic(state, subject_id)

    # Always pass user_id (or resolve from state.learner.id) — never DEFAULT_USER_ID
    save_state(state, user_id=user_id)


def apply_taxonomy_proposals(state, routing, focus_subject_id=None):
    """
    Conservatively apply optional routing.taxonomy proposals from the LLM.
    Never deletes subjects. Only parent/related/aliases.
    Returns list of human-readable change notes (for debug log).
    """
    if not isinstance(routing, dict):
        return []

    tax = routing.get("taxonomy")
    if not isinstance(tax, dict):
        # allow flat optional fields for simpler models
        tax = {}
        if routing.get("parent_id"):
            tax["parent_id"] = routing.get("parent_id")
        if routing.get("related_ids"):
            tax["related_ids"] = routing.get("related_ids")
        if routing.get("add_aliases"):
            tax["add_aliases"] = routing.get("add_aliases")
        if not tax:
            return []

    notes = []
    subjects = state.get("subjects") or {}
    focus = focus_subject_id or (state.get("active_session") or {}).get("subject_id")
    focus = normalize_id(focus) if focus else None

    # parent_id for focus (or explicit child_id)
    parent_id = tax.get("parent_id")
    child_id = normalize_id(tax.get("child_id") or focus or "")
    if parent_id and child_id:
        pid = resolve_subject_id(state, parent_id, title=str(parent_id))
        if not pid:
            pid = normalize_id(parent_id)
        if pid in subjects and child_id in subjects and pid != child_id:
            if link_subjects(state, child_id, pid, related=False):
                notes.append(f"parent: {child_id} → {pid}")

    # related links
    for rid in tax.get("related_ids") or []:
        if not focus:
            break
        other = resolve_subject_id(state, rid, title=str(rid)) or normalize_id(rid)
        if other in subjects and focus in subjects and other != focus:
            if link_subjects(state, focus, other, related=True):
                notes.append(f"related: {focus} ↔ {other}")

    # aliases on focus subject (soft merge: name maps to existing id)
    if focus and focus in subjects:
        aliases = subjects[focus].setdefault("aliases", [])
        for a in tax.get("add_aliases") or []:
            a = str(a).strip()
            if not a or len(a) > 60:
                continue
            if a not in aliases and normalize_id(a) != focus:
                aliases.append(a)
                notes.append(f"alias: {focus} += {a!r}")

    # concept aliases under focus
    concept_id = normalize_id(tax.get("concept_id") or "")
    if focus and concept_id and focus in subjects:
        concepts = subjects[focus].get("concepts") or {}
        if concept_id in concepts:
            caliases = concepts[concept_id].setdefault("aliases", [])
            for a in tax.get("concept_aliases") or []:
                a = str(a).strip()
                if a and normalize_id(a) and normalize_id(a) not in caliases:
                    caliases.append(a)
                    notes.append(f"concept alias: {concept_id} += {a!r}")

    if notes:
        state.setdefault("meta", {}).setdefault("taxonomy_events", []).append({
            "date": datetime.now().isoformat(),
            "type": "llm_taxonomy",
            "notes": notes,
        })
        state["meta"]["taxonomy_events"] = state["meta"]["taxonomy_events"][-40:]

    return notes


def apply_routing(state, routing, conversation):
    """
    Handle LLM routing intent.
    Returns:
      None          → continue normal assessment path
      "handled"     → list/clarify done, skip assessment
      "switched"    → subject switched, skip assessment
      "new_subject" → new subject created, skip assessment
    """
    if not isinstance(routing, dict):
        return None

    action = str(routing.get("action") or "continue").strip().lower()

    # Taxonomy proposals can apply on any action (including continue)
    # Deferred until we know the focus subject after switch/new.

    if action in ("", "continue", "none"):
        notes = apply_taxonomy_proposals(state, routing)
        if notes:
            print(c(f"  [taxonomy] {'; '.join(notes)}", GRAY))
        return None

    # ----- list_subjects -----
    if action == "list_subjects":
        print_subjects(state)
        return "handled"

    # ----- clarify -----
    if action == "clarify":
        return "handled"

    # ----- switch -----
    if action == "switch":
        raw_id = routing.get("subject_id") or routing.get("subject")
        if not raw_id:
            return None

        # Resolve against existing subjects (id, title, aliases)
        resolved = resolve_subject_id(state, raw_id, title=str(raw_id))
        matches = find_matching_subjects(state, str(raw_id))
        if resolved and resolved in state.get("subjects", {}):
            best_id = resolved
        elif matches and matches[0][1] >= 50:
            best_id = matches[0][0]
        elif normalize_id(raw_id) in state.get("subjects", {}):
            best_id = normalize_id(raw_id)
        else:
            print()
            print(c(
                f"Onderwerp \"{raw_id}\" niet gevonden in je state.",
                YELLOW
            ))
            print("Beschikbare onderwerpen:")
            print_subjects(state)
            return "handled"

        active = state["active_session"]
        if active.get("active") and active.get("subject_id") != best_id:
            close_session(state, active.get("resume_instruction"))

        start_session(state, best_id, is_resume=True)
        conversation.clear()
        show_resume_banner(state, best_id)
        apply_taxonomy_proposals(state, routing, focus_subject_id=best_id)
        return "switched"

    # ----- new_subject -----
    if action == "new_subject":
        title = routing.get("proposed_title") or routing.get("subject")
        if not title or not str(title).strip():
            return None

        title = str(title).strip()
        if len(title) > 60 or title.count(" ") > 5:
            print()
            print(c(
                "Voorgestelde titel is te lang. Gebruik /new <kort onderwerp>.",
                YELLOW
            ))
            return "handled"

        active = state["active_session"]
        if active.get("active"):
            close_session(state, active.get("resume_instruction"))

        # Optional parent from taxonomy
        tax = routing.get("taxonomy") if isinstance(routing.get("taxonomy"), dict) else {}
        parent_id = tax.get("parent_id") or routing.get("parent_id")
        if parent_id:
            parent_id = resolve_subject_id(state, parent_id, title=str(parent_id)) or normalize_id(parent_id)
            if parent_id not in state.get("subjects", {}):
                parent_id = None

        subject_id = ensure_subject(state, title, title, parent_id=parent_id)
        start_session(state, subject_id, pending_goal=True)
        conversation.clear()

        notes = apply_taxonomy_proposals(state, routing, focus_subject_id=subject_id)

        print()
        print(c(f"Nieuw onderwerp: {title}", GREEN))
        if parent_id and parent_id in state["subjects"]:
            print(c(
                f"  (onder: {state['subjects'][parent_id].get('title', parent_id)})",
                GRAY
            ))
        if notes:
            print(c(f"  [taxonomy] {'; '.join(notes)}", GRAY))
        print()
        print("Wat wil je met dit onderwerp bereiken?")
        print("(Beschrijf je leerdoel in één of twee zinnen.)")
        print()
        return "new_subject"

    return None


def close_session(state, resume_instruction=None, user_id=None):

    active = state["active_session"]

    # Prefer explicit instruction, else open unanswered thread / last question
    if not resume_instruction:
        for t in reversed(active.get("open_threads") or []):
            if isinstance(t, dict) and t.get("status") in ("open", "scaffolded", "hinted"):
                q = (t.get("q") or "").strip()
                if q:
                    resume_instruction = q
                    break
        if not resume_instruction:
            resume_instruction = (
                active.get("last_tutor_question")
                or active.get("resume_instruction")
            )
    if resume_instruction:
        active["resume_instruction"] = resume_instruction

    active["active"] = False
    active["last_activity"] = datetime.now().isoformat()
    active["just_resumed"] = False
    active["question_number"] = 0
    active["hint_count"] = 0
    active["must_advance"] = False
    active["force_scaffold"] = False
    active["force_full_teach"] = False
    active["stuck_signal"] = False
    active["repeat_streak"] = 0
    # Keep at most one open thread as resume seed; drop closed clutter
    threads = active.get("open_threads") or []
    opens = [t for t in threads if isinstance(t, dict) and t.get("status") in ("open", "scaffolded")]
    active["open_threads"] = opens[-1:] if opens else []
    if active.get("recent_questions"):
        active["recent_questions"] = list(active["recent_questions"])[-2:]
    if active.get("banned_questions"):
        active["banned_questions"] = list(active["banned_questions"])[-4:]

    state["history"].append({
        "date": datetime.now().isoformat(),
        "subject_id": active.get("subject_id"),
        "concept_id": active.get("current_concept_id"),
        "question_number": active.get("question_number", 0),
        "resume_instruction": active.get("resume_instruction")
    })

    state["history"] = state["history"][-100:]
    # Always pass user_id (or resolve from state.learner.id) — never DEFAULT_USER_ID
    save_state(state, user_id=user_id)


# ============================================================
# STATE DISPLAY
# ============================================================

def print_state_summary(state):

    divider()

    print(
        c(
            "LEARNER STATE",
            BOLD + MAGENTA
        )
    )

    divider()

    print()

    print(
        f"Subjects: {len(state['subjects'])}"
    )

    total_concepts = 0

    for subject_id, subject in state[
        "subjects"
    ].items():

        concepts = subject.get(
            "concepts",
            {}
        )

        total_concepts += len(
            concepts
        )

        print()
        print(
            c(
                f"  {subject.get('title', subject_id)}",
                BOLD
            )
        )
        goal = subject.get("goal")
        if goal:
            print(f"    goal: {str(goal)[:70]}{'...' if len(str(goal)) > 70 else ''}")

        for concept_id, concept in concepts.items():

            mastery = average_mastery(
                concept
            )

            print(
                f"    {concept_id}: "
                f"{mastery:.2f} "
                f"(K {concept.get('knowledge', 0):.2f}, "
                f"R {concept.get('retrieval', 0):.2f}, "
                f"A {concept.get('application', 0):.2f}, "
                f"E {concept.get('explanation', 0):.2f}, "
                f"T {concept.get('transfer', 0):.2f})"
            )

            open_mc = sum(
                1
                for m in concept.get(
                    "misconceptions",
                    []
                )
                if (
                    isinstance(m, dict)
                    and m.get(
                        "status",
                        "open"
                    ) != "resolved"
                )
            )

            if open_mc:
                print(
                    c(
                        f"      misconceptions open: {open_mc}",
                        YELLOW
                    )
                )

    print()

    print(
        f"Concepts: {total_concepts}"
    )

    print(
        f"Due reviews: {len(state.get('review_queue', []))}"
    )

    print()

    active = state[
        "active_session"
    ]

    print(
        f"Active session: {active.get('active')}"
    )

    print(
        f"Current subject: {active.get('subject_id')}"
    )

    print(
        f"Current concept: {active.get('current_concept_id')}"
    )

    print(
        f"Questions: {active.get('question_number', 0)}"
    )
    thread = active.get("session_thread")
    if thread:
        print(f"Thread: {thread[:120]}{'...' if len(str(thread)) > 120 else ''}")
    last_q = active.get("last_tutor_question")
    if last_q:
        print(f"Last Q: {last_q[:100]}{'...' if len(str(last_q)) > 100 else ''}")

    print()

    divider()


# ============================================================
# COMMANDS
# ============================================================




def format_concept_tree(state):
    """Return concept tree as string (for web/CLI without printing)."""
    import io
    import re
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        print_concept_tree(state)
    raw = buf.getvalue()
    # Strip ANSI color codes for web / plain clients
    return re.sub(r"\[[0-9;]*m", "", raw).strip()

def print_concept_tree(state):
    """Show subject → concept parent/child tree + open MC counts."""
    print()
    print(c("─" * 60, GRAY))
    print(c("CONCEPT TREE", BOLD + CYAN))
    print(c("─" * 60, GRAY))
    subjects = state.get("subjects") or {}
    if not subjects:
        print("  (geen onderwerpen)")
        print()
        return
    for sid, sub in subjects.items():
        title = (sub or {}).get("title") or sid
        print(f"  {c(str(title), BOLD)}  ({sid})")
        concepts = (sub or {}).get("concepts") or {}
        children = {}
        for cid, cobj in concepts.items():
            p = (cobj or {}).get("parent_concept_id")
            if p:
                children.setdefault(p, []).append(cid)
        roots = [
            cid for cid, cobj in concepts.items()
            if not (cobj or {}).get("parent_concept_id")
            or (cobj or {}).get("parent_concept_id") not in concepts
        ]

        def _line(cid, indent=2):
            cobj = concepts.get(cid) or {}
            try:
                dims = [
                    float(cobj.get(d) or 0)
                    for d in ("knowledge", "retrieval", "application", "explanation", "transfer")
                ]
                avg = sum(dims) / 5.0
            except Exception:
                avg = 0.0
            open_mc = sum(
                1
                for m in (cobj or {}).get("misconceptions") or []
                if isinstance(m, dict) and m.get("status") == "open"
            )
            mc = f", {open_mc} open MC" if open_mc else ""
            label = cobj.get("title") or cid
            print(" " * indent + f"├─ {label}  avg={avg:.2f}{mc}")
            for ch in children.get(cid) or []:
                _line(ch, indent + 3)

        seen = set()
        for r in roots:
            if r in seen:
                continue
            _line(r)
            # mark subtree
            stack = [r]
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                stack.extend(children.get(n) or [])
        for cid in concepts:
            if cid not in seen:
                _line(cid)
    print(c("─" * 60, GRAY))
    print()


def print_help():

    print()
    print(c("COMMANDS", BOLD + CYAN))
    print()
    print("  /state              Show learner summary")
    print("  /state full         Write full JSON to learner_state_full.json + summary")
    print("  /state dump [path]  Same (optional filename)")
    print("  /subjects           List all subjects")
    print("  /tree               Show concept parent/child tree")
    print("  /new <subject>      Start a new subject/session")
    print("  /switch <subject>   Save current session and switch")
    print("  /resume             Resume saved session")
    print("  /review             Show due reviews")
    print("  /reset              Reset conversation context")
    print("  /quit               Save and exit")
    print("  /help               Show commands")
    print()
    print(c("Natuurlijke taal (elke taal):", GRAY))
    print("  \"ik wil verder met agents\"")
    print("  \"let's go back to the sun\"")
    print("  \"welke onderwerpen heb ik?\"")
    print("  \"je veux apprendre le Python\"")
    print()


def print_subjects(state):

    divider()
    print(c("SUBJECTS", BOLD + MAGENTA))
    divider()
    print()

    subjects = state.get("subjects", {})

    if not subjects:
        print("Nog geen onderwerpen. Start met /new <onderwerp>")
        print()
        return

    for sid, subject in sorted(subjects.items(), key=lambda x: x[1].get("title", x[0]).lower()):
        title = subject.get("title", sid)
        goal = subject.get("goal")
        concepts = subject.get("concepts", {})
        n_concepts = len(concepts)
        n_open_mc = 0
        for cpt in concepts.values():
            for m in cpt.get("misconceptions", []):
                if isinstance(m, dict) and m.get("status", "open") != "resolved":
                    n_open_mc += 1

        print(c(f"  {title}", BOLD))
        print(f"    id        : {sid}")
        pid = subject.get("parent_id")
        if pid and pid in subjects:
            print(f"    parent    : {subjects[pid].get('title', pid)}")
        related = subject.get("related") or []
        if related:
            rel_titles = [
                subjects[r].get("title", r) if r in subjects else r
                for r in related[:5]
            ]
            print(f"    related   : {', '.join(rel_titles)}")
        if goal:
            print(f"    goal      : {goal[:80]}{'...' if len(str(goal)) > 80 else ''}")
        print(f"    concepts  : {n_concepts}")
        print(f"    status    : {subject_status_line(state, sid)}")
        if n_open_mc:
            print(c(f"    open MC   : {n_open_mc}", YELLOW))
        print()

    divider()


def print_reviews(state):

    rebuild_review_queue(
        state
    )

    queue = state[
        "review_queue"
    ]

    divider()

    print(
        c(
            "REVIEW QUEUE",
            BOLD + YELLOW
        )
    )

    divider()

    print()

    if not queue:
        print("Geen reviews verschuldigd.")
        print()
        return

    for item in queue:

        subject_id = item[
            "subject_id"
        ]

        concept_id = item[
            "concept_id"
        ]

        print(
            f"  {subject_id} / {concept_id}"
        )

    print()


# ============================================================
# MAIN TUTOR
# ============================================================

def main():
    """Thin CLI: banner + input loop calling core.handle_turn (same path as web)."""
    import core as C

    print()
    print(c("============================================================", CYAN))
    print(c("                 SOCRATIC OFFLINE TUTOR", BOLD + CYAN))
    print(c(f"                         v{__version__}", CYAN))
    print(c("============================================================", CYAN))
    print()
    import os
    user_id = (os.environ.get("TUTOR_USER") or "").strip().lower()
    if not user_id:
        # Multi-user: simple CLI picker (no password; machine-local trust)
        try:
            import auth as _auth
            names = _auth.list_usernames()
        except Exception:
            names = []
        if len(names) > 1:
            print("Beschikbare accounts:", ", ".join(names))
            print(f"(Of: TUTOR_USER={DEFAULT_USER_ID} python tutor.py)")
            try:
                choice = input(f"User [{DEFAULT_USER_ID}]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                choice = ""
            user_id = choice if choice in names else (
                DEFAULT_USER_ID if DEFAULT_USER_ID in names else (names[0] if names else DEFAULT_USER_ID)
            )
        else:
            user_id = DEFAULT_USER_ID
    state_path = resolve_state_path(user_id)
    print(f"Model : {MODEL_NAME}")
    print(f"Think : {THINK}  (False = no chain-of-thought)")
    print(f"Stream: {STREAM}")
    print(f"User  : {user_id}")
    print(f"State : {state_path}")
    print()

    state = load_state(user_id=user_id)
    # Guard: if file somehow has another learner.id, do not keep teaching as them
    try:
        lid = str((state.get("learner") or {}).get("id") or "").lower()
        if lid and lid != user_id:
            print(c(
                f"WAARSCHUWING: state learner.id={lid!r} ≠ user {user_id!r}. "
                f"Controleer data/users/{user_id}/ vs legacy learner_state.json",
                YELLOW,
            ))
    except Exception:
        pass
    rebuild_review_queue(state)
    save_state(state, user_id=user_id)
    conversation: list = []

    active = state.get("active_session") or {}
    if active.get("active") and active.get("subject_id"):
        sid = active["subject_id"]
        sub = (state.get("subjects") or {}).get(sid) or {}
        title = sub.get("title") or sid
        print(c(f"Open sessie gevonden: {title}", YELLOW))
        if sub.get("goal"):
            g = str(sub.get("goal"))
            print(f"Leerdoel: {g[:120]}{'…' if len(g) > 120 else ''}")
        print("Nog geen vraag — kies zelf:")
        print(c('  "ik wil verder"  /  "ik wil verder met …"  /  /subjects  /  /tree', CYAN))
        print()
        # Retrieval on first real turn, but do not dump a question until the learner engages
        active["just_resumed"] = True
        active["current_activity"] = active.get("current_activity") or "RETRIEVAL"
        save_state(state, user_id=user_id)
    else:
        n_subjects = len(state.get("subjects") or {})
        if n_subjects > 0:
            print(f"Je hebt {n_subjects} onderwerp(en). Hervat met:")
            print(c('  "ik wil verder met agents"', CYAN))
            print("  /subjects")
            print("  /new <nieuw onderwerp>")
            print()
        else:
            print("Typ /new <onderwerp> om te beginnen.")
            print()
            print("Voorbeelden:")
            print("  /new AI-agents")
            print("  /new Python")
            print("  /new waterzuivering")
            print()
            print("Daarna beschrijf je in gewone taal wat je wilt leren.")
            print()

    while True:
        show_you_prompt()
        try:
            user_input = input("> ")
        except (KeyboardInterrupt, EOFError):
            print()
            print(c("Sessie wordt opgeslagen...", YELLOW))
            act = state.get("active_session") or {}
            if act.get("active"):
                close_session(state, act.get("resume_instruction"))
            save_state(state, user_id=user_id)
            print(c("Saved.", GREEN))
            break

        user_input = (user_input or "").strip()
        if not user_input:
            continue

        # Optional: dump full JSON to file for analysis (in addition to handle_turn text)
        low = user_input.lower()
        if low == "/state full" or low.startswith("/state dump") or low.startswith("/state full "):
            dump_path = Path("learner_state_full.json")
            parts = user_input.split(None, 2)
            if len(parts) >= 3:
                dump_path = Path(parts[2].strip() or "learner_state_full.json")
            try:
                dump_path.write_text(
                    json.dumps(state, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(c(f"Full state written to: {dump_path.resolve()}", GREEN))
            except Exception as e:
                print(c(f"Could not write dump: {e}", RED))

        try:
            result = C.handle_turn(
                user_input,
                state=state,
                conversation=conversation,
                save=True,
                stream=STREAM,
                user_id=user_id,
            )
        except Exception as e:
            print(c(f"Turn error: {e}", RED))
            continue

        # Reload state reference if handle_turn mutated nested objects (same dict)
        kind = (result or {}).get("kind") or "message"
        answer = (result or {}).get("response") or ""
        stats = (result or {}).get("stats") or {}

        if kind == "quit":
            print()
            print(c(answer or "Session ended.", GREEN))
            print()
            break

        if kind == "resume":
            r = (result or {}).get("resume") or {}
            title = r.get("title") or ""
            print(c(f"Hervat: {title}", BOLD + CYAN) if title else "")
            if r.get("goal"):
                print(f"Leerdoel : {r.get('goal')}")
            recent = r.get("recent_concepts") or []
            if recent:
                print("Recent   : " + ", ".join(
                    (c.get("title") if isinstance(c, dict) else str(c)) for c in recent
                ))
            q = answer or r.get("resume_question") or ""
            if q:
                print(c("Eerst even ophalen:", YELLOW))
                streamed = bool(stats.get("streamed")) or bool(
                    (result or {}).get("streamed_response")
                )
                show_tutor(q, already_streamed=streamed)
            _print_cli_stats(stats)
            continue

        if kind in ("help", "state", "state_full", "debug", "reset", "reviews"):
            print()
            print(answer)
            print()
            continue

        if kind == "tree":
            print()
            print(answer)
            print()
            continue

        if kind == "subjects":
            print()
            print(c("SUBJECTS", BOLD + CYAN))
            for s in (result or {}).get("subjects") or []:
                print(f"  {s.get('title')}  (id={s.get('id')})")
                if s.get("goal"):
                    g = str(s["goal"])
                    print(f"    goal: {g[:70]}{'…' if len(g) > 70 else ''}")
                st = s.get("status")
                if st:
                    print(f"    {st}")
            if answer:
                print()
                show_tutor(
                    answer,
                    already_streamed=bool(stats.get("streamed"))
                    or bool((result or {}).get("streamed_response")),
                )
            print()
            continue

        if kind in ("new_subject", "clarify", "message") or answer:
            streamed = bool(stats.get("streamed")) or bool(
                (result or {}).get("streamed_response")
            )
            show_tutor(answer, already_streamed=streamed)
            _print_cli_stats(stats)
            continue

        if not result.get("ok"):
            print(c(answer or "Onbekende fout.", RED))


def _print_cli_stats(stats: dict) -> None:
    if not stats:
        return
    bits = []
    if stats.get("eval_count") is not None:
        bits.append(f"out={stats['eval_count']}")
    if stats.get("prompt_eval_count") is not None:
        bits.append(f"in={stats['prompt_eval_count']}")
    if stats.get("total_s") is not None:
        bits.append(f"{stats['total_s']}s")
    if stats.get("ttft_s") is not None:
        bits.append(f"ttft={stats['ttft_s']}")
    if bits:
        print(c("  [" + " · ".join(str(b) for b in bits) + "]", YELLOW))


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()