# docs/STRATA_MODELS.md — copy/paste later

# List (friendly)          Launch command
# iq3_s                    strata launch --model iq3_s --context 64k --port 8081 --restart --yes --no-tui
# iq3_xxs                  strata launch --model iq3_xxs --context 64k --port 8081 --restart --yes --no-tui
# glimmer                  strata launch --model INT4-Q4_K --context 64k --port 8081 --restart --yes --no-tui
# qwen4 ultra              strata launch --family qwen4-35b-a3b --model Ultra --context 64k --port 8081 --restart --yes --no-tui

# Na launch altijd:
#   curl -s http://127.0.0.1:8081/v1/models | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])"
# → dat is TUTOR_MODEL

# Tutor bench env:
#   export TUTOR_BACKEND=openai TUTOR_API_BASE=http://127.0.0.1:8081/v1
#   export TUTOR_THINK=0 KNOWLEDGE_DENSE=0
#   export TUTOR_NLI=1 VERIFY_NLI_DEVICE=cpu KNOWLEDGE_RERANK_DEVICE=cpu