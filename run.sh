#!/usr/bin/env bash
# run.sh — launch the Frankl proof search UI + agent harness
# Usage:
#   ./run.sh                        # Streamlit UI + 1 harness agent (LM Studio default)
#   ./run.sh --agents 3             # 3 parallel harness agents
#   ./run.sh --milestone M3         # focus all agents on M3
#   ./run.sh --ui-only              # just the dashboard, no agents
#   ./run.sh --model deepseek-r1:8b --base-url http://localhost:11434/v1

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/.venv/bin/activate"
HARNESS="$SCRIPT_DIR/frankl_proof_env/harness.py"
UI="$SCRIPT_DIR/frankl_proof_env/ui.py"

# ── Defaults ──────────────────────────────────────────────────────────────────
N_AGENTS=1
MILESTONE=""
MODEL="deepseek-r1-distill-qwen-7b"   # typical LM Studio model name
BASE_URL="http://localhost:1234/v1"    # LM Studio OpenAI-compat endpoint
UI_ONLY=false
UI_PORT=8501
TURNS=30

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --agents)     N_AGENTS="$2";   shift 2 ;;
    --milestone)  MILESTONE="$2";  shift 2 ;;
    --model)      MODEL="$2";      shift 2 ;;
    --base-url)   BASE_URL="$2";   shift 2 ;;
    --turns)      TURNS="$2";      shift 2 ;;
    --port)       UI_PORT="$2";    shift 2 ;;
    --ui-only)    UI_ONLY=true;    shift   ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# ── Activate venv ─────────────────────────────────────────────────────────────
if [[ ! -f "$VENV" ]]; then
  echo "ERROR: venv not found at $VENV"
  echo "  Run: python3 -m venv .venv && source .venv/bin/activate && uv pip install -r requirements.txt"
  exit 1
fi
source "$VENV"

# ── Cleanup on exit ───────────────────────────────────────────────────────────
PIDS=()
cleanup() {
  echo -e "\n\nShutting down..."
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null
  echo "Done."
}
trap cleanup EXIT INT TERM

# ── Launch Streamlit ──────────────────────────────────────────────────────────
echo "Starting Streamlit dashboard on http://localhost:$UI_PORT ..."
streamlit run "$UI" \
  --server.port "$UI_PORT" \
  --server.headless true \
  --browser.gatherUsageStats false \
  &>/tmp/frankl_ui.log &
UI_PID=$!
PIDS+=("$UI_PID")
sleep 2   # give Streamlit a moment to bind

if ! kill -0 "$UI_PID" 2>/dev/null; then
  echo "ERROR: Streamlit failed to start. Check /tmp/frankl_ui.log"
  cat /tmp/frankl_ui.log
  exit 1
fi
echo "  Dashboard running (PID $UI_PID)"

# ── Open browser ──────────────────────────────────────────────────────────────
if command -v open &>/dev/null; then
  open "http://localhost:$UI_PORT"
elif command -v xdg-open &>/dev/null; then
  xdg-open "http://localhost:$UI_PORT"
fi

# ── Launch harness agents ─────────────────────────────────────────────────────
if [[ "$UI_ONLY" == false ]]; then
  echo ""
  echo "Launching $N_AGENTS harness agent(s)..."
  echo "  Model:    $MODEL"
  echo "  Endpoint: $BASE_URL"
  echo "  Turns:    $TURNS"
  [[ -n "$MILESTONE" ]] && echo "  Milestone: $MILESTONE"
  echo ""

  HARNESS_ARGS=(
    --backend ollama
    --base-url "$BASE_URL"
    --model "$MODEL"
    --turns "$TURNS"
  )
  [[ -n "$MILESTONE" ]] && HARNESS_ARGS+=(--milestone "$MILESTONE")

  for i in $(seq 1 "$N_AGENTS"); do
    echo "  Starting agent $i/$N_AGENTS..."
    python3 "$HARNESS" "${HARNESS_ARGS[@]}" \
      &>/tmp/frankl_agent_$i.log &
    PIDS+=("$!")
    sleep 0.5   # stagger slightly so round numbers don't collide
  done

  echo ""
  echo "All agents started. Logs: /tmp/frankl_agent_*.log"
fi

# ── Wait ──────────────────────────────────────────────────────────────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Frankl Proof Search running"
echo "  Dashboard → http://localhost:$UI_PORT"
echo "  Press Ctrl+C to stop everything"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

wait
