"""Shared multi-agent surface (registry + agent adapters)."""
from agentkit.agent_registry import (
    AgentRegistry,
    AgentSpec,
    ensure_default_agents,
    get_registry,
    reset_registry_for_tests,
)

__all__ = [
    "AgentRegistry",
    "AgentSpec",
    "ensure_default_agents",
    "get_registry",
    "reset_registry_for_tests",
]
