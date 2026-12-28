#!/usr/bin/env bash
set -euo pipefail
cd ~/dev/tutor
source .venv/bin/activate

export TUTOR_BACKEND=openai
export TUTOR_API_BASE=http://127.0.0.1:8081/v1
export TUTOR_THINK=0
export TUTOR_NLI=1 VERIFY_NLI_DEVICE=cpu KNOWLEDGE_RERANK_DEVICE=cpu
export KNOWLEDGE_DENSE=0

MODELS=(
  iq3_s
  iq3_xxs
  glimmer-int4-q4_k
  qwen4-35b-a3b-ultra
)

CTX=65536
# bij OOM op qwen4: CTX=32768 en die regel opnieuw

for M in "${MODELS[@]}"; do
  echo "======== LAUNCH $M ========"
  strata launch \
    --model "$M" \
    --context "$CTX" \
    --vision off \
    --no-tui \
    --yes \
    --tune skip \
    --port 8081 \
    --restart \
    --output json

  sleep 3
  API_ID=$(curl -sS -m 15 http://127.0.0.1:8081/v1/models \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['data'][0]['id'])")
  echo "API model id: $API_ID"
  export TUTOR_MODEL="$API_ID"

  python -c "
from llm import ask_model
t,s=ask_model([{'role':'user','content':'Zeg alleen: ok'}], stream=False, think=False, num_predict=32)
print('smoke', repr(t)[:40], s.get('model'), s.get('backend'))
"

  SAFE=${API_ID//[\/:]/_}
  echo "======== SIM $API_ID ========"
  python packages/tutor_app/tools/sim_run.py --live --student llm \
    --personas "confident_wrong" \
    --scenarios "ems_ev_boost_under_parent" \
    --seeds "0,1" --max-turns 8 \
    --run-id "bench_strata_${SAFE}" --write-run \
    || echo "WARN: sim failed for $API_ID"
done

echo "ALL DONE"