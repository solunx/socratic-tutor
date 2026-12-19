"""Multi-agent contracts (Neon #12).

Minimal surfaces so a gateway or host can plug in a Tutor, research agent, or
summary agent without importing tutor internals.
"""
from agents.protocol import AgentProtocol, KnowledgeClient, VerifyClient

__all__ = ["AgentProtocol", "KnowledgeClient", "VerifyClient"]
