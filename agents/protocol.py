"""
AgentProtocol + thin clients for shared knowledge/verify (Neon #12).

Design rules:
  - Infrastructure (knowledge, verify, llm) must not import agent internals.
  - Agents may use infrastructure freely.
  - Gateway should depend on AgentProtocol, not on core.handle_turn by name.

Usage (any agent)::

    from knowledge.api import retrieve, hybrid_search
    from verify.api import check_claim

    pack = retrieve("claim text", max_snippets=6)
    r = check_claim("claim text", pack.get("snippets") or [])

Tutor loop still uses ``tutor.turn_evidence`` / ``tutor.focus`` for session wiring.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class AgentProtocol(Protocol):
    """Minimal turn-based agent surface for a multi-agent gateway."""

    agent_id: str

    def bootstrap(self, user_id: str, **kwargs: Any) -> dict[str, Any]:
        """Return initial state / greeting payload."""
        ...

    def turn(
        self,
        message: str,
        *,
        state: dict[str, Any] | None = None,
        conversation: list | None = None,
        user_id: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Handle one user message; return response dict (text, state, stats, …)."""
        ...

    def reset(self, user_id: str = "", **kwargs: Any) -> dict[str, Any]:
        """Clear session state for this user/agent."""
        ...


class KnowledgeClient:
    """Stable façade over ``knowledge.api`` for non-tutor agents."""

    def retrieve(self, query: str, **kwargs: Any) -> dict[str, Any]:
        from knowledge.api import retrieve
        return retrieve(query, **kwargs)

    def hybrid_search(self, query: str, **kwargs: Any) -> list:
        from knowledge.api import hybrid_search
        return hybrid_search(query, **kwargs)

    def multi_query_search(self, queries, **kwargs: Any) -> list:
        from knowledge.api import multi_query_search
        return multi_query_search(queries, **kwargs)


class VerifyClient:
    """Stable façade over ``verify.api`` for non-tutor agents."""

    def check_claim(self, claim: str, evidence, **kwargs: Any):
        from verify.api import check_claim
        return check_claim(claim, evidence, **kwargs)

    def decompose(self, text: str, **kwargs: Any):
        from verify.decompose import decompose_claims
        return decompose_claims(text, **kwargs)


__all__ = ["AgentProtocol", "KnowledgeClient", "VerifyClient"]
