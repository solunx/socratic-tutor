#!/usr/bin/env python3
"""Minimal stderr progress + ETA for long CLI jobs (reindex, sim, …).

No third-party deps. Safe to import from tools and knowledge.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field


def _fmt_secs(s: float) -> str:
    if s < 0 or s != s:  # NaN
        return "?"
    s = int(s)
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


@dataclass
class Progress:
    """Track N units of work with live ETA on stderr."""

    total: int
    label: str = "progress"
    stall_secs: float = 120.0  # warn if one unit takes longer
    heartbeat_secs: float = 15.0  # print heartbeat while waiting
    file: object = field(default_factory=lambda: sys.stderr)

    done: int = 0
    ok: int = 0
    fail: int = 0
    cache_hit: int = 0
    t0: float = field(default_factory=time.monotonic)
    _unit_t0: float = field(default_factory=time.monotonic)
    _last_hb: float = field(default_factory=time.monotonic)
    _unit_label: str = ""
    warnings: list[str] = field(default_factory=list)

    def start_unit(self, name: str = "") -> None:
        self._unit_t0 = time.monotonic()
        self._last_hb = self._unit_t0
        self._unit_label = name or f"#{self.done + 1}"

    def heartbeat(self, note: str = "") -> None:
        """Call from a wait loop; prints at most every heartbeat_secs."""
        now = time.monotonic()
        if now - self._last_hb < self.heartbeat_secs:
            return
        self._last_hb = now
        waited = now - self._unit_t0
        msg = f"  … still working on {self._unit_label} ({_fmt_secs(waited)} elapsed)"
        if note:
            msg += f" — {note}"
        if waited >= self.stall_secs:
            msg += "  [STALL? unusually long]"
            self.warnings.append(f"stall:{self._unit_label}:{int(waited)}s")
        print(msg, file=self.file, flush=True)

    def finish_unit(self, *, ok: bool = True, cache: bool = False, detail: str = "") -> None:
        elapsed = time.monotonic() - self._unit_t0
        self.done += 1
        if cache:
            self.cache_hit += 1
        if ok:
            self.ok += 1
        else:
            self.fail += 1
        if elapsed >= self.stall_secs:
            self.warnings.append(f"slow:{self._unit_label}:{elapsed:.1f}s")
            flag = " SLOW"
        else:
            flag = ""
        rate = self.done / max(1e-6, time.monotonic() - self.t0)
        remain = max(0, self.total - self.done)
        eta = remain / rate if rate > 0 else float("nan")
        pct = 100.0 * self.done / max(1, self.total)
        line = (
            f"[{self.done}/{self.total} {pct:5.1f}%] "
            f"eta={_fmt_secs(eta)}  "
            f"{self._unit_label}  "
            f"{elapsed:.1f}s{flag}"
        )
        if cache:
            line += "  (cache)"
        if detail:
            line += f"  {detail}"
        print(line, file=self.file, flush=True)

    def summary(self) -> None:
        total_t = time.monotonic() - self.t0
        print(
            f"{self.label} done: {self.done}/{self.total} in {_fmt_secs(total_t)}  "
            f"ok={self.ok} fail={self.fail} cache_hit={self.cache_hit}",
            file=self.file,
            flush=True,
        )
        if self.warnings:
            print(f"  flags ({len(self.warnings)}):", file=self.file, flush=True)
            for w in self.warnings[:20]:
                print(f"    - {w}", file=self.file, flush=True)
            if len(self.warnings) > 20:
                print(f"    … +{len(self.warnings) - 20} more", file=self.file, flush=True)
