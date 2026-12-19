# Knowledge / retrieval module

Standalone capability: **find grounded snippets** from local notes and
(optional) Wikipedia. Not tutor-specific. Other agents should plug in here
instead of reimplementing search.

## Public API

```python
from knowledge.api import retrieve, retrieve_local, format_for_prompt

pack = retrieve("EV Boost zonder import", max_snippets=3)
# pack["status"] in {"found", "weak", "not_found"}
# pack["snippets"] — list of {source, title, text, url, kind, score?}

# Offline / no wiki:
pack = retrieve_local("same query", limit=4)

# For an LLM system message:
block = format_for_prompt(pack, max_chars=1600)
```

`retrieve` never raises. Empty / failed search → `status="not_found"`.

## Layout

| Path | Role |
|------|------|
| `api.py` | **Stable contract** for all consumers |
| `verify.py` | Combines backends + hybrid first-stage + optional CE rerank |
| `hybrid.py` | RRF fusion, hybrid_search, multi_query_search (agent-safe) |
| `dense.py` | Multilingual embedding index + cosine search (lazy load) |
| `rerank.py` | Multilingual cross-encoder stage-2 (lazy load) |
| `local_docs.py` | Local markdown under `knowledge/docs/` (or `TUTOR_KNOWLEDGE_DIR`) |
| `wiki.py` | Wikipedia MediaWiki API (best-effort) |
| `chunking.py` | Section-aware chunks |
| `contextual.py` | Anthropic-style contextual prefixes at ingest (optional) |
| `turn_evidence.py` | **Tutor-only**: query from session + UI footer |
| `focus.py` | **Tutor-only**: learner focus phrase for ranking hints |
| `docs/` | Local lesson / domain notes (gitignored if private) |

## Design principles

1. **Retrieval ≠ tutoring.** Policy, judge, Socratic turns live in `core` /
   `policy` / `tutor`. This package only answers: *what text supports this query?*
2. **Backends are swappable.** Replace or add vector/BM25 behind `api.retrieve`
   without changing agent call sites.
3. **Industry defaults for chunking.** Prefer section (`##`) boundaries, then
   size-limited pieces with ~12% overlap on hard splits — not one whole file
   as a single blob.
4. **Hybrid + two-stage rank (production RAG default).** Sparse lexical + dense
   embeddings fused with RRF → optional multilingual cross-encoder rerank → top-k.
   Sparse and dense share stable ``chunk_id`` (`{doc_id}:{index}`) so RRF fuses
   query-centered excerpts with full-chunk dense hits. Dense also applies
   optional ``focus_tokens`` demotion (same idea as sparse) so a parallel
   regime cannot dominate after fusion.
5. **Citations stay Python-owned.** Agents display `sources` from the pack;
   the model does not invent URLs.

## Hybrid first-stage + rerank

```python
from knowledge.api import retrieve, hybrid_search, multi_query_search, rrf_fuse, rerank_snippets

pack = retrieve("claim text", max_snippets=3)
# pack["first_stage"] in {"hybrid", "sparse", "none"}
# pack["reranked"] is True when the cross-encoder ran

# Direct hybrid (sparse + dense RRF) over local docs:
hits = hybrid_search("same relation, different words", limit=8)

# Multi-query expansion (caller supplies phrasings; no domain lists):
hits = multi_query_search(["original claim", "neutral restatement"], limit=8)

# Fuse any ranked lists you already have:
merged = rrf_fuse([list_a, list_b], top_k=5)
```

| Env | Effect |
|-----|--------|
| `KNOWLEDGE_HYBRID=0` | Sparse-only first stage (no RRF with dense) |
| `KNOWLEDGE_CONTEXTUAL=1` | Prepend LLM situating prefixes to chunks at ingest (Anthropic Contextual Retrieval). Cached under `knowledge/.cache/contextual/`. Citations still use original text. |
| `KNOWLEDGE_CONTEXTUAL_MODEL` | Ollama model for enrichment (default tutor model / `qwen3.8:27b`) |
| `OLLAMA_HOST` | Ollama base URL for enrichment (default `http://localhost:11434`) |
| `KNOWLEDGE_CONTEXTUAL_NUM_PREDICT` | Max tokens for context prefix (default 256) |
| `KNOWLEDGE_CONTEXTUAL_TIMEOUT` | HTTP timeout seconds per chunk (default 180) |
| `KNOWLEDGE_DENSE=0` | Disable embedding index |
| `KNOWLEDGE_DENSE_MODEL` | HF model id (default `intfloat/multilingual-e5-small`) |
| `KNOWLEDGE_RRF_K` | RRF constant (default `60`) |
| `KNOWLEDGE_RERANK=0` / `TUTOR_RERANK=0` | Skip cross-encoder stage-2 |
| `KNOWLEDGE_RERANK_MODEL` | HF model id (default `BAAI/bge-reranker-v2-m3`) |
| `KNOWLEDGE_VERIFY_SCORE_RATIO` | Keep rank-2+ only if score ≥ score₁ × ratio (default `0.80`) |
| `KNOWLEDGE_VERIFY_SCORE_GAP` | Optional absolute gap vs rank-1 |
| `VERIFY_NLI_CASCADE` | `1` (default): NLI stops at first decisive premise; `0` = full scan |

First use downloads weights (cached). Same torch/transformers stack as `verify/`.
If dense/rerank models are missing, retrieval still works with keyword order.

**Why hybrid:** dense retrieval recovers paraphrases that share little surface
form with the source; sparse keeps exact terms. RRF merges without tuned weights.

**Verify selection (after rerank):** relative decay — not hard top-1. Two close
high scores both pass; a weak neighbour under the ratio is dropped. NLI then
walks remaining premises in rank order (cascade).

## Tutor integration

```text
handle_turn
  → turn_evidence.gather_turn_evidence(state, learner_text)
       query_for_lesson  → snippets        (prompt / teaching context)
       query_for_verify  → verify_snippets (judge + NLI; claim-first)
  → inject lesson snippets into system prompt
  → sources_payload for the web UI
```

**Claim verification uses the learner message as the primary retrieve query**
(optional short focus/subject label only). Tutor questions and gap premises are
not mixed into the verify query — same pattern as production RAG faithfulness.

Other agents skip `turn_evidence` and call `retrieve(query)` directly. For
claim checks they should also retrieve with the *claim* as query, then call
`verify.api.check_claim(claim, snippets)`.

## Env

| Variable | Effect |
|----------|--------|
| `TUTOR_EVIDENCE=0` | Tutor skips evidence for the turn |
| `TUTOR_EVIDENCE_WIKI=0` | No Wikipedia calls |
| `TUTOR_KNOWLEDGE_DIR` | Alternate docs root |


## Future backends (same API)

All of these plug in **behind** `api.retrieve` — agents keep the same call:

| Backend | Status | Notes |
|---------|--------|--------|
| Local `.md` / `.txt` | **now** | `local_docs` + `chunking` |
| Wikipedia | **now** | optional; `TUTOR_EVIDENCE_WIKI=0` disables |
| Dense embeddings | **now** | `dense.py` (multilingual-e5-small by default) |
| Hybrid RRF | **now** | `hybrid.py` fuses sparse + dense (+ multi-query) |
| External vector DB | planned | still return the same pack shape via `api.retrieve` |
| PDF / DOCX / XLSX | planned | parse → text → same chunk + rank (e.g. Docling / markitdown) |

Do not add agent-specific branching in backends. Convert to text, chunk, rank, return snippets.

### Rerank device (shared GPU with Ollama)

| Env | Meaning |
|-----|---------|
| `KNOWLEDGE_RERANK_DEVICE` | `auto` (default) / `cpu` / `cuda`. `auto` uses CUDA only if ≥ ~1.5 GiB free VRAM. |
| `KNOWLEDGE_RERANK_BATCH` | Micro-batch size (default 8). |
| `KNOWLEDGE_RERANK_MIN_FREE_GB` | VRAM threshold for `auto` (default 1.5). |

On CUDA OOM the reranker falls back to CPU for the rest of the process (one warning, no traceback spam).
Same pattern for NLI: `VERIFY_NLI_DEVICE`, `VERIFY_NLI_MIN_FREE_GB`.

## Parent-child chunks

Default on (`KNOWLEDGE_PARENT_CHILD=1`). Children are ranked; set `KNOWLEDGE_PARENT_EXPAND=1` (default) to pass the parent section as `text` to the LLM after retrieval. Disable either flag for flat child-only behaviour.
