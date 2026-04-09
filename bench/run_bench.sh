#!/bin/bash
# Run Bonsai benchmark on the current machine.
#
# Usage:
#   ./run_bench.sh /path/to/llama-cli /path/to/Bonsai-8B.gguf [threads]
#
# Outputs JSON to bench/results/<hostname>_<date>.json

set -e

LLAMA_CLI="${1:?Usage: $0 <llama-cli> <model.gguf> [threads]}"
MODEL="${2:?Usage: $0 <llama-cli> <model.gguf> [threads]}"
THREADS="${3:-$(nproc)}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS_DIR="$SCRIPT_DIR/results"
mkdir -p "$RESULTS_DIR"

HOSTNAME=$(hostname)
DATE=$(date +%Y%m%d_%H%M%S)
OUTFILE="$RESULTS_DIR/${HOSTNAME}_${DATE}.json"

echo "=== Bonsai CPU Benchmark ==="
echo "Host:    $HOSTNAME"
echo "Threads: $THREADS"
echo "Model:   $MODEL"
echo ""

# Warm up (load model into memory)
echo "Warming up..."
"$LLAMA_CLI" -m "$MODEL" -p "hi" -n 1 -t "$THREADS" -cnv -st > /dev/null 2>&1 || true

# Test 1: Short prompt speed
echo "Test 1: Short prompt..."
RESULT1=$("$LLAMA_CLI" -m "$MODEL" -p "Hello, how are you?" -n 64 -t "$THREADS" -cnv -st 2>&1 | grep "t/s" | tail -1)
PROMPT_SHORT=$(echo "$RESULT1" | grep -oP 'Prompt: \K[0-9.]+')
GEN_SHORT=$(echo "$RESULT1" | grep -oP 'Generation: \K[0-9.]+')

# Test 2: Long prompt (Japanese)
echo "Test 2: Long prompt (Japanese)..."
RESULT2=$("$LLAMA_CLI" -m "$MODEL" \
  -p "あなたはAIアシスタントです。以下の質問に日本語で詳しく回答してください。人工知能の歴史について、1950年代から現在までの主要な出来事を時系列で説明してください。" \
  -n 128 -t "$THREADS" -cnv -st 2>&1 | grep "t/s" | tail -1)
PROMPT_LONG=$(echo "$RESULT2" | grep -oP 'Prompt: \K[0-9.]+')
GEN_LONG=$(echo "$RESULT2" | grep -oP 'Generation: \K[0-9.]+')

# Test 3: llama-bench (if available)
BENCH_CLI=$(dirname "$LLAMA_CLI")/llama-bench
PP_TPS=""
TG_TPS=""
if [ -x "$BENCH_CLI" ]; then
    echo "Test 3: llama-bench..."
    BENCH_OUT=$("$BENCH_CLI" -m "$MODEL" -t "$THREADS" -n 64 -p 32 -r 1 2>&1)
    PP_TPS=$(echo "$BENCH_OUT" | grep "pp32" | awk '{print $(NF-2)}')
    TG_TPS=$(echo "$BENCH_OUT" | grep "tg64" | awk '{print $(NF-2)}')
fi

echo ""
echo "=== Results ==="
echo "Short:  Prompt ${PROMPT_SHORT:-?} t/s | Gen ${GEN_SHORT:-?} t/s"
echo "Long:   Prompt ${PROMPT_LONG:-?} t/s | Gen ${GEN_LONG:-?} t/s"
[ -n "$PP_TPS" ] && echo "Bench:  pp32 ${PP_TPS} t/s | tg64 ${TG_TPS} t/s"

# Write JSON
cat > "$OUTFILE" << ENDJSON
{
  "hostname": "$HOSTNAME",
  "date": "$(date -Iseconds)",
  "threads": $THREADS,
  "model": "$(basename "$MODEL")",
  "cpu": "$(lscpu 2>/dev/null | grep 'Model name' | sed 's/.*: *//' || sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)",
  "results": {
    "short_prompt_tps": ${PROMPT_SHORT:-null},
    "short_gen_tps": ${GEN_SHORT:-null},
    "long_prompt_tps": ${PROMPT_LONG:-null},
    "long_gen_tps": ${GEN_LONG:-null},
    "bench_pp32_tps": ${PP_TPS:-null},
    "bench_tg64_tps": ${TG_TPS:-null}
  }
}
ENDJSON

echo ""
echo "Saved to: $OUTFILE"
