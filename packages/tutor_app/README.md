# tutor-app

Socratic tutor **agent**: learner state, policy, pedagogical moves, sim.

Depends on **rag-engine** for retrieval and claim verification. Streaming LLM path stays in `llm.py` (tutor-specific); shared non-stream client is `llm_client` inside rag-engine.
