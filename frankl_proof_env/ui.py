"""
ui.py — Live dashboard for the Frankl proof search harness.

Shows:
  - Milestone chain M0→M6 with live status badges
  - Up to 4 parallel agent feeds (each running harness.py)
  - Shared ideas.md scratchpad
  - Tool-call log streaming in real time

Run:
    streamlit run frankl_proof_env/ui.py
"""

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread
from queue import Queue, Empty

import streamlit as st

# ── Paths ──────────────────────────────────────────────────────────────────────
ENV_DIR         = Path(__file__).parent
MILESTONES_FILE = ENV_DIR / "milestones.md"
IDEAS_FILE      = ENV_DIR / "ideas.md"
RESULTS_DIR     = ENV_DIR / "results"
PROJECT_DIR     = ENV_DIR.parent

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Frankl Proof Search",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.milestone-proved  { background:#1a4731; color:#4ade80; border-radius:6px; padding:4px 10px; font-weight:600; }
.milestone-progress{ background:#1e3a5f; color:#60a5fa; border-radius:6px; padding:4px 10px; font-weight:600; }
.milestone-open    { background:#2d2d2d; color:#9ca3af; border-radius:6px; padding:4px 10px; }
.milestone-blocked { background:#4a1a1a; color:#f87171; border-radius:6px; padding:4px 10px; font-weight:600; }
.tool-call  { background:#1a2744; border-left:3px solid #3b82f6; padding:6px 10px; margin:4px 0; border-radius:0 6px 6px 0; font-family:monospace; font-size:0.82em; }
.tool-result{ background:#1a2d1a; border-left:3px solid #22c55e; padding:6px 10px; margin:4px 0; border-radius:0 6px 6px 0; font-family:monospace; font-size:0.82em; }
.agent-text { color:#e2e8f0; padding:4px 0; font-size:0.88em; }
.agent-box  { border:1px solid #374151; border-radius:8px; padding:12px; background:#111827; height:420px; overflow-y:auto; }
div[data-testid="stMetricValue"] { font-size:1.6rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ───────────────────────────────────────────────
def _init():
    defaults = {
        "agents": {},          # agent_id → {"proc": Popen, "lines": list, "queue": Queue}
        "agent_counter": 0,
        "auto_refresh": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()


# ── Milestone parser ───────────────────────────────────────────────────────────
STATUS_ORDER  = ["PROVED", "IN_PROGRESS", "BLOCKED", "OPEN"]
STATUS_CLASS  = {
    "PROVED":      "milestone-proved",
    "IN_PROGRESS": "milestone-progress",
    "BLOCKED":     "milestone-blocked",
    "OPEN":        "milestone-open",
}
STATUS_ICON   = {"PROVED": "✅", "IN_PROGRESS": "🔄", "BLOCKED": "🚫", "OPEN": "⬜"}

def parse_milestones() -> list[dict]:
    if not MILESTONES_FILE.exists():
        return []
    text = MILESTONES_FILE.read_text()
    milestones = []
    for block in re.split(r'\n---\n', text):
        m = re.search(r'### (M\w+) — (.+)', block)
        s = re.search(r'\*\*Status:\*\*\s*([^\n]+)', block)
        if m and s:
            raw_status = s.group(1).strip()
            status = "OPEN"
            for k in STATUS_ORDER:
                if k in raw_status.upper():
                    status = k
                    break
            notes = re.findall(r'^- (.+)$', block, re.MULTILINE)
            milestones.append({
                "id":     m.group(1),
                "title":  m.group(2).strip(),
                "status": status,
                "notes":  notes[-3:],  # last 3 progress notes
            })
    return milestones


# ── Agent process management ───────────────────────────────────────────────────
def _stream_proc(agent_id: str, proc, queue: Queue):
    """Background thread: read proc stdout line by line into queue."""
    for line in iter(proc.stdout.readline, ""):
        queue.put(line.rstrip())
    queue.put(None)  # sentinel


def launch_agent(backend: str, base_url: str, model: str,
                 milestone: str, turns: int) -> str:
    agent_id = f"agent_{st.session_state['agent_counter']}"
    st.session_state["agent_counter"] += 1

    cmd = [
        sys.executable, str(ENV_DIR / "harness.py"),
        "--backend", backend,
        "--base-url", base_url,
        "--model", model,
        "--turns", str(turns),
    ]
    if milestone:
        cmd += ["--milestone", milestone]

    env = os.environ.copy()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
        cwd=str(PROJECT_DIR),
        env=env,
    )
    q: Queue = Queue()
    t = Thread(target=_stream_proc, args=(agent_id, proc, q), daemon=True)
    t.start()

    st.session_state["agents"][agent_id] = {
        "proc":      proc,
        "queue":     q,
        "lines":     [],
        "started":   datetime.now().strftime("%H:%M:%S"),
        "milestone": milestone or "auto",
        "model":     model,
        "done":      False,
    }
    return agent_id


def drain_queues():
    """Pull all pending lines from every agent queue into their line buffers."""
    for aid, agent in st.session_state["agents"].items():
        q = agent["queue"]
        while True:
            try:
                line = q.get_nowait()
            except Empty:
                break
            if line is None:
                agent["done"] = True
            else:
                agent["lines"].append(line)


def classify_line(line: str) -> str:
    if line.startswith("[Tool]"):
        return "tool-call"
    if line.startswith("[Result]"):
        return "tool-result"
    if line.startswith("[DeepSeek]") or line.startswith("[Claude]"):
        return "agent-text"
    return "agent-text"


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔎 Frankl Proof Search")
    st.caption("Multi-agent proof search dashboard")
    st.divider()

    st.subheader("Launch Agent")
    backend   = st.selectbox("Backend", ["deepseek", "ollama", "vllm"])
    base_url  = st.text_input("API base URL", value={
        "deepseek": "https://api.deepseek.com/v1",
        "ollama":   "http://localhost:1234/v1",
        "vllm":     "http://localhost:8000/v1",
    }[backend])
    model_default = {
        "deepseek": "deepseek-reasoner",
        "ollama":   "deepseek-r1:8b",
        "vllm":     "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    }[backend]
    model     = st.text_input("Model", value=model_default)
    milestone = st.selectbox("Focus milestone",
                             ["auto", "M2", "M2b", "M3", "M4", "M4b", "M5", "M6"])
    turns     = st.slider("Max turns", 5, 60, 20)

    n_agents = st.number_input("Agents to launch", 1, 4, 1)

    if st.button("🚀 Launch", use_container_width=True):
        for _ in range(n_agents):
            ms = None if milestone == "auto" else milestone
            aid = launch_agent(backend, base_url, model, ms, turns)
            st.success(f"Started {aid}")

    st.divider()

    if st.session_state["agents"]:
        if st.button("🛑 Stop all agents", use_container_width=True):
            for agent in st.session_state["agents"].values():
                try:
                    agent["proc"].terminate()
                except Exception:
                    pass
            st.session_state["agents"] = {}
            st.rerun()

    auto = st.toggle("Auto-refresh (2s)", value=st.session_state["auto_refresh"])
    st.session_state["auto_refresh"] = auto


# ── Drain queues before rendering ─────────────────────────────────────────────
drain_queues()

# ── Milestone chain ────────────────────────────────────────────────────────────
st.header("Milestone Chain")

milestones = parse_milestones()
if milestones:
    proved   = sum(1 for m in milestones if m["status"] == "PROVED")
    in_prog  = sum(1 for m in milestones if m["status"] == "IN_PROGRESS")
    total    = len(milestones)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total milestones", total)
    c2.metric("Proved", proved, delta=f"{proved}/{total}")
    c3.metric("In progress", in_prog)
    c4.metric("Open", total - proved - in_prog)

    # Draw milestone chain as a row of cards
    cols = st.columns(len(milestones))
    for col, ms in zip(cols, milestones):
        css = STATUS_CLASS[ms["status"]]
        icon = STATUS_ICON[ms["status"]]
        with col:
            st.markdown(
                f"<div class='{css}'>{icon} {ms['id']}</div>"
                f"<div style='font-size:0.72em;color:#9ca3af;margin-top:4px'>"
                f"{ms['title'][:30]}...</div>",
                unsafe_allow_html=True,
            )
            if ms["notes"]:
                with st.expander("notes", expanded=False):
                    for n in ms["notes"]:
                        st.caption(n)
else:
    st.info("milestones.md not found — run from the frankl-project directory.")

st.divider()

# ── Agent feeds ────────────────────────────────────────────────────────────────
agents = st.session_state["agents"]

if not agents:
    st.info("No agents running. Launch one from the sidebar.")
else:
    st.header(f"Agent Activity  ({len(agents)} running)")
    agent_cols = st.columns(min(len(agents), 4))

    for col, (aid, agent) in zip(agent_cols, agents.items()):
        status_dot = "🟢" if not agent["done"] else "⚫"
        with col:
            st.markdown(f"**{status_dot} {aid}**")
            st.caption(
                f"Model: `{agent['model']}`  |  "
                f"Milestone: `{agent['milestone']}`  |  "
                f"Started: {agent['started']}"
            )

            # Render last N lines
            lines = agent["lines"][-80:]  # keep last 80 for rendering
            html_lines = []
            for line in lines:
                css = classify_line(line)
                escaped = (line.replace("&","&amp;").replace("<","&lt;")
                              .replace(">","&gt;"))
                html_lines.append(f"<div class='{css}'>{escaped}</div>")

            st.markdown(
                f"<div class='agent-box'>{''.join(html_lines)}</div>",
                unsafe_allow_html=True,
            )

            if agent["done"]:
                st.success("Session complete")

st.divider()

# ── Ideas scratchpad ───────────────────────────────────────────────────────────
with st.expander("📝 Shared scratchpad (ideas.md)", expanded=False):
    if IDEAS_FILE.exists():
        st.markdown(IDEAS_FILE.read_text())
    else:
        st.info("ideas.md not found.")

# ── Recent result files ────────────────────────────────────────────────────────
with st.expander("📁 Recent session results", expanded=False):
    if RESULTS_DIR.exists():
        files = sorted(RESULTS_DIR.glob("session_*.json"), reverse=True)[:5]
        if files:
            chosen = st.selectbox("Session file", [f.name for f in files])
            path = RESULTS_DIR / chosen
            with open(path) as f:
                data = json.load(f)
            st.json(data, expanded=False)
        else:
            st.info("No session files yet.")

# ── Auto-refresh ───────────────────────────────────────────────────────────────
if st.session_state["auto_refresh"] and agents:
    time.sleep(2)
    st.rerun()
