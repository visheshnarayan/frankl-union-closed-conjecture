"""
harness.py — Tool-use harness for Claude-driven Frankl proof search.

Claude is given a set of real Python tools and runs a multi-turn conversation
loop. It can propose rules, test them, see exact counterexamples, and update
milestones — all verified by actual code, not text parsing.

Usage:
    python3 harness.py                        # one full session
    python3 harness.py --milestone M3         # focus on a specific milestone
    python3 harness.py --turns 20             # limit turns per session
    python3 harness.py --model claude-opus-4-6
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT            = Path(__file__).parent.parent
ENV_DIR         = Path(__file__).parent
IDEAS_FILE      = ENV_DIR / "ideas.md"
MILESTONES_FILE = ENV_DIR / "milestones.md"
RESULTS         = ENV_DIR / "results"
RESULTS.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT))
from rl_env import sample_uc_family, is_union_closed   # type: ignore
import random

# ── Tool implementations ───────────────────────────────────────────────────────

def tool_test_rule(code: str, n_episodes: int = 500, seed: int = 42) -> dict:
    """
    Load Python rule code and test it on random union-closed families.
    Returns success rate, total counts, and up to 5 concrete failure families.
    """
    namespace: dict = {}
    try:
        exec(code, namespace)
    except Exception as e:
        return {"error": f"Code did not compile: {e}"}

    fns = {k: v for k, v in namespace.items()
           if k.startswith("rule_") and callable(v)}
    if not fns:
        return {"error": "No functions named rule_* found in code."}

    results = {}
    rng = random.Random(seed)

    for rule_name, rule_fn in fns.items():
        successes = failures = 0
        failure_examples: list[dict] = []

        for _ in range(n_episodes):
            n = rng.choice([3, 4, 4, 4, 5])
            try:
                family = sample_uc_family(n, rng)
                F_set  = set(family)
                proved = False
                for x in range(n):
                    F_bad  = [A for A in family if x not in A]
                    F_good = [A for A in family if x in A]
                    if not F_bad:
                        proved = True; break
                    mapping: dict = {}
                    injective = True
                    for A in F_bad:
                        try:
                            B   = rule_fn(A, F_good, x)
                            img = A | B
                            if img not in F_set or img in mapping.values():
                                injective = False; break
                            mapping[A] = img
                        except Exception:
                            injective = False; break
                    if injective:
                        proved = True; break

                if proved:
                    successes += 1
                else:
                    failures += 1
                    if len(failure_examples) < 5:
                        failure_examples.append({
                            "n": n,
                            "family": [sorted(s) for s in
                                       sorted(family, key=lambda s: (len(s), sorted(s)))],
                        })
            except Exception:
                failures += 1

        total = successes + failures
        results[rule_name] = {
            "success_rate": round(successes / total, 4) if total else 0,
            "successes": successes,
            "failures": failures,
            "total": total,
            "failure_families": failure_examples,
        }

    return results


def tool_check_family(family_json: list[list[int]], code: str) -> dict:
    """
    Given a specific family (as list of sorted sets) and rule code,
    check whether the rule is injective for each element.
    Returns per-element results and the first collision found.
    """
    family = [frozenset(s) for s in family_json]
    if not is_union_closed(family):
        return {"error": "Family is not union-closed."}

    namespace: dict = {}
    try:
        exec(code, namespace)
    except Exception as e:
        return {"error": f"Code error: {e}"}

    fns = {k: v for k, v in namespace.items()
           if k.startswith("rule_") and callable(v)}
    if not fns:
        return {"error": "No rule_* function found."}

    rule_fn = next(iter(fns.values()))
    n = max((max(s) for s in family if s), default=-1) + 1
    F_set = set(family)
    per_element = {}

    for x in range(n):
        F_bad  = [A for A in family if x not in A]
        F_good = [A for A in family if x in A]
        if not F_bad:
            per_element[x] = {"injective": True, "reason": "F_bad is empty"}
            continue
        if not F_good:
            per_element[x] = {"injective": False, "reason": "F_good is empty, no B available"}
            continue

        mapping: dict = {}
        collision = None
        for A in F_bad:
            try:
                B   = rule_fn(A, F_good, x)
                img = A | B
                if img not in F_set:
                    collision = {"type": "image_not_in_F",
                                 "A": sorted(A), "B": sorted(B), "img": sorted(img)}
                    break
                if img in mapping.values():
                    prev_A = next(a for a, v in mapping.items() if v == img)
                    collision = {"type": "collision",
                                 "A": sorted(A), "A_prime": sorted(prev_A),
                                 "shared_image": sorted(img)}
                    break
                mapping[A] = img
            except Exception as e:
                collision = {"type": "exception", "A": sorted(A), "error": str(e)}
                break

        per_element[x] = {
            "injective": collision is None,
            "collision": collision,
            "F_bad_size": len(F_bad),
            "F_good_size": len(F_good),
        }

    any_injective = any(v["injective"] for v in per_element.values())
    return {"family": family_json, "per_element": per_element,
            "conjecture_holds": any_injective}


def tool_read_milestones() -> str:
    """Return the full contents of milestones.md."""
    if MILESTONES_FILE.exists():
        return MILESTONES_FILE.read_text()
    return "(milestones.md not found)"


def tool_read_ideas() -> str:
    """Return the full contents of ideas.md (shared agent memory)."""
    if IDEAS_FILE.exists():
        return IDEAS_FILE.read_text()
    return "(ideas.md not found)"


def tool_advance_milestone(milestone_id: str, new_status: str, note: str) -> str:
    """
    Update a milestone status and append a progress note.
    new_status should be one of: IN_PROGRESS, PROVED, BLOCKED.
    Returns confirmation string.
    """
    if not MILESTONES_FILE.exists():
        return "Error: milestones.md not found."
    text = MILESTONES_FILE.read_text()
    # Update status
    text = re.sub(
        rf"(### {re.escape(milestone_id)} [^\n]*\n[\s\S]*?\*\*Status:\*\*) [^\n]+",
        rf"\1 {new_status}",
        text, count=1,
    )
    # Append progress note
    idx = text.find(f"### {milestone_id} ")
    if idx >= 0:
        marker = "<!-- Agents append progress here -->"
        pos = text.find(marker, idx)
        if pos >= 0:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M")
            text = text[:pos] + f"- {ts}: {note}\n" + text[pos:]
    MILESTONES_FILE.write_text(text)
    return f"Milestone {milestone_id} updated to {new_status}."


def tool_append_idea(section: str, content: str) -> str:
    """Append content to ideas.md under the given section marker."""
    if not IDEAS_FILE.exists():
        return "Error: ideas.md not found."
    text = IDEAS_FILE.read_text()
    marker = f"<!-- {section} -->"
    if marker in text:
        text = text.replace(marker, f"{content}\n\n{marker}")
    else:
        text += f"\n\n### {section}\n{content}\n"
    IDEAS_FILE.write_text(text)
    return f"Appended to section '{section}'."


# ── Tool definitions (OpenAI/DeepSeek tool-use format) ────────────────────────
# DeepSeek's API is OpenAI-compatible: tools use {"type":"function","function":{...}}

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "test_rule",
            "description": (
                "Test a Python B-selection rule on random union-closed families. "
                "Returns exact success rate and up to 5 concrete failure families. "
                "Rule functions must be named rule_<anything> and have signature "
                "rule_fn(A: frozenset, F_good: list[frozenset], x: int) -> frozenset."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string",
                             "description": "Python source code defining one or more rule_* functions."},
                    "n_episodes": {"type": "integer",
                                   "description": "Number of random families to test on (default 500)."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_family",
            "description": (
                "Check a specific union-closed family against a rule. "
                "Returns per-element injectivity results and the first collision found. "
                "Use this to deeply analyse a failure family returned by test_rule."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "family_json": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "integer"}},
                        "description": "Family as list of sorted sets, e.g. [[], [0], [1], [0,1]]",
                    },
                    "code": {"type": "string",
                             "description": "Python source defining the rule_* function to test."},
                },
                "required": ["family_json", "code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_milestones",
            "description": "Read the current milestone chain (M0–M6) with statuses and progress notes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_ideas",
            "description": "Read the shared ideas scratchpad (known facts, open questions, prior results).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "advance_milestone",
            "description": (
                "Update a milestone status and append a dated progress note. "
                "Only call this when you have concrete evidence. "
                "new_status: IN_PROGRESS | PROVED | BLOCKED"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "milestone_id": {"type": "string", "description": "e.g. M2, M3, M4b"},
                    "new_status":   {"type": "string", "enum": ["IN_PROGRESS", "PROVED", "BLOCKED"]},
                    "note":         {"type": "string", "description": "Evidence or reason (1-2 sentences)."},
                },
                "required": ["milestone_id", "new_status", "note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_idea",
            "description": "Save a finding to ideas.md for other agents to see.",
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {"type": "string",
                                "description": "Section name, e.g. 'New Rule Ideas'"},
                    "content": {"type": "string", "description": "Markdown content to append."},
                },
                "required": ["section", "content"],
            },
        },
    },
]

# ── Tool dispatcher ────────────────────────────────────────────────────────────

def dispatch_tool(name: str, inputs: dict) -> Any:
    if name == "test_rule":
        return tool_test_rule(inputs["code"], inputs.get("n_episodes", 500))
    if name == "check_family":
        return tool_check_family(inputs["family_json"], inputs["code"])
    if name == "read_milestones":
        return tool_read_milestones()
    if name == "read_ideas":
        return tool_read_ideas()
    if name == "advance_milestone":
        return tool_advance_milestone(
            inputs["milestone_id"], inputs["new_status"], inputs["note"])
    if name == "append_idea":
        return tool_append_idea(inputs["section"], inputs["content"])
    return f"Unknown tool: {name}"


# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a mathematician and software engineer working on Frankl's \
union-closed sets conjecture.

GOAL: Find a B-selection rule B(A, F, x) such that for every nontrivial union-closed \
family F and element x, the map φ(A) = A ∪ B(A) is injective on F⁻ = {A ∈ F | x ∉ A}.
Injectivity gives |F⁺| ≥ |F⁻|, hence element x appears in ≥ |F|/2 sets. This proves \
Frankl's conjecture.

You have tools to test rules on real data, inspect specific counterexamples, read and \
update the shared milestone chain, and record findings. Work methodically:

1. Start by reading milestones and ideas to understand the current state.
2. Identify the lowest open milestone and focus on it.
3. Propose a rule, test it with test_rule (use n_episodes≥500 for reliable estimates).
4. If it fails, use check_family on failure cases to understand WHY it fails.
5. Refine the rule based on what you learn.
6. If a rule hits 100% over 500+ episodes AND you have a mathematical argument for why \
   it's injective, call advance_milestone.
7. Save any significant new rule or insight with append_idea.

Be rigorous: do not advance a milestone unless you have both empirical evidence AND a \
mathematical argument. A 100% rate on 500 episodes is necessary but not sufficient — \
write out why the rule is injective before claiming PROVED.

To call a tool, output a JSON block in this exact format (one per tool call):
[TOOL_REQUEST]
{"name": "tool_name", "arguments": {"param": "value"}}
[END_TOOL_REQUEST]"""


# ── Main session loop (OpenAI-compatible: DeepSeek / local vLLM) ───────────────

def run_session(
    model: str,
    max_turns: int,
    focus_milestone: str | None,
    base_url: str,
    api_key: str,
) -> None:
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)

    initial = (
        "Start by reading the current milestones and ideas, "
        "then work on the lowest open milestone."
    )
    if focus_milestone:
        initial = (
            f"Focus on milestone {focus_milestone}. "
            "Read milestones first, then work on it."
        )

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": initial},
    ]
    turn = 0

    print(f"\n{'='*60}")
    print(f"Frankl Proof Search — DeepSeek Tool-Use Harness")
    print(f"Model: {model}  |  Endpoint: {base_url}  |  Max turns: {max_turns}")
    print(f"{'='*60}\n")

    while turn < max_turns:
        turn += 1
        print(f"\n--- Turn {turn}/{max_turns} ---")

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=4096,
        )

        msg = response.choices[0].message
        content_text = msg.content or ""

        # Strip <think>...</think> blocks (DeepSeek R1 reasoning traces)
        visible_text = re.sub(r'<think>.*?</think>', '', content_text, flags=re.DOTALL).strip()
        if visible_text:
            print(f"\n[Model] {visible_text[:600]}")

        # ── Resolve tool calls ─────────────────────────────────────────────────
        # Priority 1: native OpenAI tool_calls field (proper function-calling models)
        # Priority 2: text fallback for models that write [TOOL_REQUEST]{...}[END_TOOL_REQUEST]
        #             or ```json\n{"name":...,"arguments":...}\n``` style blocks

        tool_calls_to_run: list[dict] = []   # list of {"id", "name", "args"}

        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    args = {}
                tool_calls_to_run.append({
                    "id": tc.id, "name": tc.function.name, "args": args})
        else:
            # Text fallback: parse tool calls embedded in prose
            # Supports patterns:
            #   [TOOL_REQUEST]\n{"name": "foo", "arguments": {...}}\n[END_TOOL_REQUEST]
            #   {"name": "foo", "arguments": {...}}
            patterns = [
                r'\[TOOL_REQUEST\]\s*(\{.*?\})\s*\[END_TOOL_REQUEST\]',
                r'```(?:json)?\s*(\{"name"\s*:.*?\})\s*```',
                r'(\{"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{.*?\}\s*\})',
            ]
            found: list[dict] = []
            for pat in patterns:
                for m in re.finditer(pat, content_text, re.DOTALL):
                    try:
                        obj = json.loads(m.group(1))
                        if "name" in obj:
                            found.append(obj)
                    except json.JSONDecodeError:
                        pass
                if found:
                    break

            for i, obj in enumerate(found):
                args = obj.get("arguments", obj.get("args", obj.get("input", {})))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                tool_calls_to_run.append({
                    "id": f"fallback_{turn}_{i}",
                    "name": obj["name"],
                    "args": args,
                })

        # Add assistant message to history (with or without native tool_calls)
        messages.append({
            "role": "assistant",
            "content": content_text,
            **({"tool_calls": [tc.model_dump() for tc in msg.tool_calls]}
               if msg.tool_calls else {}),
        })

        # No tool calls — either done or model drifted into prose without acting
        if not tool_calls_to_run:
            # If we're less than halfway through turns, nudge it to keep working
            if turn < max_turns // 2:
                print("\n[Nudging model to continue using tools...]")
                messages.append({
                    "role": "user",
                    "content": (
                        "Good analysis. Now take the next concrete action: "
                        "propose a specific rule and test it with test_rule, "
                        "or use check_family on one of the failure families. "
                        "Use a [TOOL_REQUEST] block."
                    ),
                })
                continue
            print("\n[Session complete — no more tool calls]")
            break

        # Execute tool calls and feed results back
        for tc in tool_calls_to_run:
            print(f"\n[Tool] {tc['name']}({json.dumps({k: str(v)[:100] for k,v in tc['args'].items()})})")
            result = dispatch_tool(tc["name"], tc["args"])
            result_str = json.dumps(result, indent=2) if not isinstance(result, str) else result
            print(f"[Result] {result_str[:400]}{'...' if len(result_str) > 400 else ''}")

            # OpenAI role "tool" requires a tool_call_id — use fallback id if needed
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result_str,
            })

    else:
        print(f"\n[Reached max_turns={max_turns}]")

    # Save transcript
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"session_{ts}.json"
    with open(out, "w") as f:
        json.dump({"model": model, "base_url": base_url, "turns": turn,
                   "messages": messages}, f, indent=2, default=str)
    print(f"\nSession saved to {out}")


# ── CLI ────────────────────────────────────────────────────────────────────────

DEFAULT_ENDPOINTS = {
    "deepseek":  "https://api.deepseek.com/v1",
    "ollama":    "http://localhost:11434/v1",   # Ollama's OpenAI-compat endpoint
    "vllm":      "http://localhost:8000/v1",    # vLLM default
}

DEFAULT_MODELS = {
    "deepseek":  "deepseek-reasoner",           # DeepSeek-R1 (best for math)
    "ollama":    "deepseek-r1:8b",
    "vllm":      "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DeepSeek/Ollama tool-use harness for Frankl proof search.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          # DeepSeek hosted API (cheapest for strong reasoning)
          export DEEPSEEK_API_KEY=sk-...
          python3 harness.py --backend deepseek

          # Local Ollama (free, needs `ollama pull deepseek-r1:8b` first)
          python3 harness.py --backend ollama

          # Local vLLM on GPU cluster
          python3 harness.py --backend vllm --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B

          # Focus on a milestone, run 3 sessions back-to-back
          python3 harness.py --backend deepseek --milestone M3 --sessions 3
        """),
    )
    parser.add_argument("--backend",   choices=["deepseek", "ollama", "vllm"], default="deepseek",
                        help="Which backend to use (default: deepseek)")
    parser.add_argument("--model",     default=None,
                        help="Override model name")
    parser.add_argument("--base-url",  default=None,
                        help="Override API base URL")
    parser.add_argument("--turns",     type=int, default=30,
                        help="Max turns per session (default: 30)")
    parser.add_argument("--milestone", default=None,
                        help="Focus on a specific milestone, e.g. M3")
    parser.add_argument("--sessions",  type=int, default=1,
                        help="Number of sequential sessions (default: 1)")
    args = parser.parse_args()

    base_url = args.base_url or DEFAULT_ENDPOINTS[args.backend]
    model    = args.model    or DEFAULT_MODELS[args.backend]

    # Resolve API key
    if args.backend == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            print("ERROR: DEEPSEEK_API_KEY not set.")
            print("  Get a key at https://platform.deepseek.com/")
            print("  export DEEPSEEK_API_KEY='sk-...'")
            sys.exit(1)
    else:
        # Ollama / vLLM don't need a real key
        api_key = os.environ.get("OPENAI_API_KEY", "ollama")

    for i in range(args.sessions):
        if args.sessions > 1:
            print(f"\n{'#'*60}\nSession {i+1}/{args.sessions}\n{'#'*60}")
        run_session(model, args.turns, args.milestone, base_url, api_key)
        if i < args.sessions - 1:
            time.sleep(2)


if __name__ == "__main__":
    main()
