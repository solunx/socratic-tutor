"""
Tutor agent adapter — wires ``core`` / ``tutor`` into AgentRegistry.

Gateway imports this once at startup so ``agent=tutor`` resolves without
hardcoded ``if agent != "tutor"`` branches for *existence* checks.
Tutor-specific session/thread logic can still live in the gateway until a
full physical split; routing goes through the registry.
"""
from __future__ import annotations

from typing import Any


def _turn(message: str, *, user_id: str, state=None, conversation=None, **kwargs) -> dict[str, Any]:
    import core
    # Pass through known handle_turn options only
    allowed = {
        "save", "stream", "on_response_delta", "agent",
        "live_print", "think",
    }
    extra = {k: v for k, v in kwargs.items() if k in allowed}
    return core.handle_turn(
        message,
        state=state,
        conversation=conversation,
        user_id=user_id,
        **extra,
    )


def _bootstrap(user_id: str) -> dict[str, Any]:
    import core
    return core.bootstrap(user_id=user_id)


def register_tutor(reg=None):
    """Attach tutor callables on the registry (replace stub if present)."""
    from agentkit.agent_registry import AgentSpec, ensure_default_agents, get_registry

    reg = reg or get_registry()
    ensure_default_agents(reg)
    reg.register(
        AgentSpec(
            id="tutor",
            title="Socratic Tutor",
            description="Evidence-grounded tutoring agent",
            turn=_turn,
            bootstrap=_bootstrap,
            uses_knowledge=True,
            uses_verify=True,
            supports_stream=True,
        ),
        replace=True,
    )
    return reg
