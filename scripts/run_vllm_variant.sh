#!/usr/bin/env bash
# One vLLM variant end to end: start server, check val correctness, benchmark, stop server.
# Benchmarks run only if val arg_exact is within 0.02 of the HF reference.
#
# Usage: scripts/run_vllm_variant.sh NAME MODEL_NAME HF_REFERENCE_JSON [server args...]
# Example:
#   scripts/run_vllm_variant.sh native_base Qwen/Qwen2.5-0.5B-Instruct \
#       results/val_base_native.json --model-impl vllm
set -uo pipefail
NAME=$1; MODEL_NAME=$2; REF=$3; shift 3
P=~/venvs/vllm/bin/python
ART=~/llm-lab-artifacts
OUT=$ART/vllm_opt
mkdir -p "$OUT" "$ART/logs"
rm -f "$ART/vllm/${NAME}_startup.json"
$P -u scripts/vllm_server.py --name "$NAME" "$@" > "$ART/logs/server_$NAME.out" 2>&1 &
for _ in $(seq 1 180); do
  [ -f "$ART/vllm/${NAME}_startup.json" ] && break
  if grep -q "server exited\|did not become ready" "$ART/logs/server_$NAME.out"; then
    echo "[$NAME] SERVER FAILED"; tail -3 "$ART/logs/server_$NAME.out"
    grep -iE "error|exception" "$ART/vllm/${NAME}_server.log" | tail -5; exit 1
  fi
  sleep 5
done
grep READY "$ART/logs/server_$NAME.out"
stop_server() { pkill -f "vllm serve" ; for _ in $(seq 1 30); do sleep 2; pgrep -f "vllm serve" >/dev/null || break; done; }
$P -u scripts/eval_vllm.py --split val --model-name "$MODEL_NAME" --name "vllm_val_$NAME" \
  --compare "$REF" --out-dir "$OUT" | grep "^vllm_val"
OK=$(python3 -c "
import json
a = json.load(open('$OUT/vllm_val_$NAME.json'))['metrics']['all']['arg_exact']['mean']
b = json.load(open('$REF'))['metrics']['all']['arg_exact']['mean']
print('yes' if abs(a - b) <= 0.02 else 'no')")
if [ "$OK" != "yes" ]; then echo "[$NAME] val does not match HF reference; not benchmarking"; stop_server; exit 2; fi
ST="$ART/vllm/${NAME}_startup.json"
$P -u scripts/bench_serving.py --model-name "$MODEL_NAME" --name "vllm_${NAME}_fixed128" \
  --concurrency 1 32 --startup "$ST" --out-dir "$OUT" | grep "c="
$P -u scripts/bench_serving.py --model-name "$MODEL_NAME" --name "vllm_${NAME}_natural" \
  --natural-stop --concurrency 16 --startup "$ST" --out-dir "$OUT" | grep "c="
stop_server
echo "[$NAME] done"
