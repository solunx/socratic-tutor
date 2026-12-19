"""
AgentRegistry — thin map from agent id → capabilities.

Neon #4 / multi-agent: the gateway must not hardcode "tutor only".
Agents register optional hooks; knowledge retrieve + claim verify are
shared platform services available to every agent.

This module has **no** FastAPI dependency so unit tests stay pure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class AgentSpec:
    """Minimal agent contract the gateway can route to.

    Optional callables (Protocol-style, duck-typed):
      - turn(message, *, user_id, state, conversation, **kw) -> dict
      - bootstrap(user_id) -> dict
      - reset(user_id) -> dict | None

    Streaming stays gateway-owned for now (SSE plumbing); agents that need
    custom streaming can set ``supports_stream=True`` and provide ``turn``.
    """
    id: str
    title: str = ""
    description: str = ""
    turn: Callable[..., Any] | None = None
    bootstrap: Callable[..., Any] | None = None
    reset: Callable[..., Any] | None = None
    # Feature flags
    uses_knowledge: bool = True
    uses_verify: bool = True
    supports_stream: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    # Backward-compat aliases used by earlier wiring
    @property
    def handle_turn(self) -> Callable[..., Any] | None:
        return self.turn


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentSpec] = {}

    def register(self, spec: AgentSpec, *, replace: bool = True) -> None:
        if not spec.id or not str(spec.id).strip():
            raise ValueError("agent id required")
        aid = str(spec.id).strip()
        if not replace and aid in self._agents:
            raise ValueError(f"agent {aid!r} already registered")
        self._agents[aid] = spec

    def get(self, agent_id: str) -> AgentSpec | None:
        return self._agents.get(str(agent_id or "").strip())

    def require(self, agent_id: str) -> AgentSpec:
        spec = self.get(agent_id)
        if spec is None:
            known = ", ".join(sorted(self._agents)) or "(none)"
            raise KeyError(f"unknown agent {agent_id!r}; known: {known}")
        return spec

    def list_ids(self) -> list[str]:
        return sorted(self._agents)

    def public_list(self) -> list[dict[str, Any]]:
        out = []
        for aid in self.list_ids():
            s = self._agents[aid]
            out.append(
                {
                    "id": s.id,
                    "title": s.title or s.id,
                    "description": s.description,
                    "uses_knowledge": s.uses_knowledge,
                    "uses_verify": s.uses_verify,
                    "supports_stream": s.supports_stream,
                    "has_turn": s.turn is not None,
                    "has_bootstrap": s.bootstrap is not None,
                }
            )
        return out


_REGISTRY: AgentRegistry | None = None


def get_registry() -> AgentRegistry:
    """Process-wide registry (lazy). Prefer ``ensure_default_agents()`` at startup."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = AgentRegistry()
        ensure_default_agents(_REGISTRY)
    return _REGISTRY


def ensure_default_agents(reg: AgentRegistry | None = None) -> AgentRegistry:
    """Register built-in agents if missing. Safe to call multiple times."""
    reg = reg or get_registry()
    if reg.get("tutor") is None:
        # Spec without callables — gateway may attach turn/bootstrap at import
        reg.register(
            AgentSpec(
                id="tutor",
                title="Socratic Tutor",
                description="Evidence-grounded tutoring agent",
                uses_knowledge=True,
                uses_verify=True,
                supports_stream=True,
            )
        )
    return reg


def reset_registry_for_tests() -> None:
    global _REGISTRY
    _REGISTRY = None


__all__ = [
    "AgentSpec",
    "AgentRegistry",
    "get_registry",
    "ensure_default_agents",
    "reset_registry_for_tests",
]
