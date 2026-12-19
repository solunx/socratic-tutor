"""AgentRegistry — multi-agent catalog without FastAPI."""
from agentkit.agent_registry import (
    AgentRegistry,
    AgentSpec,
    ensure_default_agents,
    get_registry,
    reset_registry_for_tests,
)


def test_default_registry_has_tutor():
    reset_registry_for_tests()
    reg = get_registry()
    assert "tutor" in reg.list_ids()
    assert reg.get("tutor").uses_knowledge is True


def test_register_second_agent():
    reset_registry_for_tests()
    reg = get_registry()
    reg.register(AgentSpec(id="research", title="Research", uses_verify=True))
    assert set(reg.list_ids()) >= {"tutor", "research"}
    pub = reg.public_list()
    ids = {a["id"] for a in pub}
    assert "research" in ids


def test_require_unknown():
    reset_registry_for_tests()
    reg = get_registry()
    try:
        reg.require("nope")
        assert False, "expected KeyError"
    except KeyError:
        pass


def test_tutor_agent_register_attaches_turn():
    reset_registry_for_tests()
    from agentkit.tutor_agent import register_tutor
    reg = register_tutor()
    spec = reg.require("tutor")
    assert spec.turn is not None
    assert spec.bootstrap is not None
    assert callable(spec.turn)
