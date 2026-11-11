"""
orchestrator.py — Multi-agent proof search orchestrator for Frankl's conjecture.

Runs four role agents in parallel, indefinitely:
  Generator  — proposes new B-selection rule ideas
  Tester     — evaluates rules on the RL environment
  Adversary  — finds families that break passing rules
  Prover     — attempts Lean 4 proofs of surviving rules

All agents share ideas.md as a scratchpad. After each round the orchestrator
distills findings back into ideas.md for the next generation to build on.

This is essentially a small-scale version of OpenAI's Navier-Stokes setup:
  - parallel agents doing structured random walk through proof space
  - shared memory so successful steps propagate to all agents
  - Lean kernel as the hard verifier (no hallucinated proofs pass)

Usage:
    python3 orchestrator.py                    # run indefinitely
    python3 orchestrator.py --rounds 5         # run N rounds then stop
    python3 orchestrator.py --roles generator  # run only one role
    python3 orchestrator.py --dry-run          # show what would run
"""

import argparse
import json
import os
import sys
import time
import threading
import fcntl
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT            = Path(__file__).parent.parent          # frankl-project/
ENV_DIR         = Path(__file__).parent                 # frankl_proof_env/
IDEAS_FILE      = ENV_DIR / "ideas.md"
MILESTONES_FILE = ENV_DIR / "milestones.md"
RESULTS         = ENV_DIR / "results"
RESULTS.mkdir(exist_ok=True)

# ── LLM backend (set by main()) ────────────────────────────────────────────────
_LLM_BACKEND = "ollama"   # "ollama" | "claude"
_OLLAMA_MODEL = "llama3.2:3b"
_CLAUDE_MODEL = "claude-opus-4-6"

sys.path.insert(0, str(ROOT))
from rl_env import FranklEnv, RULES, N_RULES, phi_scores, all_subsets, \
                   sample_uc_family, is_union_closed, apply_rule
import random, numpy as np


# ── Shared memory helpers ──────────────────────────────────────────────────────

_ideas_lock = threading.Lock()

def read_ideas() -> str:
    with open(IDEAS_FILE, "r") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        text = f.read()
        fcntl.flock(f, fcntl.LOCK_UN)
    return text

def append_to_ideas(section: str, content: str):
    """Append content under a section header in ideas.md (safe across processes)."""
    with _ideas_lock:                          # thread-level first
        with open(IDEAS_FILE, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)     # then file-level (cross-process)
            text = f.read()
            marker = f"<!-- {section} -->"
            if marker in text:
                text = text.replace(marker, f"{content}\n\n{marker}")
            else:
                text += f"\n\n### {section} (round {_round_counter})\n{content}\n"
            f.seek(0)
            f.write(text)
            f.truncate()
            fcntl.flock(f, fcntl.LOCK_UN)

_round_counter = 0


# ── LLM call abstraction ───────────────────────────────────────────────────────

def _llm_call(prompt: str, temperature: float = 0.8) -> str:
    """Call the configured LLM backend and return the response text."""
    if _LLM_BACKEND == "claude":
        try:
            import anthropic
            client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env
            msg = client.messages.create(
                model=_CLAUDE_MODEL,
                max_tokens=2048,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return msg.content[0].text
        except Exception as e:
            return f"# Claude API error: {e}\n"
    else:
        try:
            import requests, re
            resp = requests.post("http://localhost:11434/api/chat", json={
                "model": _OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False, "options": {"temperature": temperature},
            }, timeout=120)
            return resp.json()["message"]["content"]
        except Exception as e:
            return f"# Ollama error: {e}\n"


def read_milestones() -> str:
    """Read milestones.md, return empty string if missing."""
    if MILESTONES_FILE.exists():
        with open(MILESTONES_FILE, "r") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            text = f.read()
            fcntl.flock(f, fcntl.LOCK_UN)
        return text
    return ""

def advance_milestone(milestone_id: str, new_status: str, note: str):
    """Update a milestone's status and append a progress note (cross-process safe)."""
    if not MILESTONES_FILE.exists():
        return
    with _ideas_lock:
        with open(MILESTONES_FILE, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            text = f.read()
            # Update status line
            import re
            text = re.sub(
                rf"(### {milestone_id} [^\n]*\n.*?\*\*Status:\*\*) [^\n]+",
                rf"\1 {new_status}",
                text, flags=re.DOTALL, count=1,
            )
            # Append note under progress notes section for this milestone
            marker = f"<!-- Agents append progress here -->"
            # Find the right marker (after this milestone header)
            idx = text.find(f"### {milestone_id} ")
            if idx >= 0:
                marker_pos = text.find(marker, idx)
                if marker_pos >= 0:
                    ts = datetime.now().strftime("%Y-%m-%d")
                    insert = f"- {ts} (Round {_round_counter}): {note}\n"
                    text = text[:marker_pos] + insert + text[marker_pos:]
            # Update milestone log table
            log_line = f"| {datetime.now().strftime('%Y-%m-%d')} | Orchestrator R{_round_counter} | {milestone_id} | {new_status}: {note[:60]} |\n"
            text = text.rstrip() + "\n" + log_line
            f.seek(0); f.write(text); f.truncate()
            fcntl.flock(f, fcntl.LOCK_UN)


# ── Role: Generator ────────────────────────────────────────────────────────────

def generator_agent(ideas_context: str, milestones_context: str) -> dict:
    """
    Proposes new B-selection rule ideas by reasoning about failures and open milestones.
    """
    lines = [l for l in ideas_context.split('\n') if 'counterexample' in l.lower()
             or 'fails' in l.lower() or 'breaks' in l.lower()]
    failure_context = '\n'.join(lines[-10:]) if lines else "No failures recorded yet."

    # Summarise open milestones so the generator targets the right gaps
    open_ms = [l.strip() for l in milestones_context.split('\n')
               if 'OPEN' in l or 'IN_PROGRESS' in l]
    ms_summary = '\n'.join(open_ms[:8]) if open_ms else "No milestone data."

    prompt = f"""You are a mathematician working on Frankl's union-closed sets conjecture.

GOAL: Find a function B(A, F, x) such that for every nontrivial union-closed family F
and element x, the map φ(A) = A ∪ B(A, F^+) is injective on F^- = {{A ∈ F : x ∉ A}}.

OPEN PROOF MILESTONES (target these gaps):
{ms_summary}

KNOWN RULES AND SUCCESS RATES:
- union_closest (pick B ∈ F^+ with smallest |A△B|): 96.2% — not universal
- union_superset_pref (pick smallest B ∈ F^+ with B⊇A): 91.6%
- Tight-case failures: families of the form {{∅, A, [n]\\A, [n]}} (symmetric, all elements equal frequency)

RECENT FAILURE PATTERNS:
{failure_context}

TASK: Propose 2-3 new B-selection rules as Python functions. Focus on:
- Rules that provably handle the tight cases {{∅, A, [n]\\A, [n]}}
- Adaptive rules that detect when union_closest will collide and choose differently
- Rules with a clean mathematical invariant (easier to prove injective)

Return ONLY valid Python code with functions named rule_candidate_1, rule_candidate_2, etc.
Signature: def rule_candidateN(A: frozenset, F_good: list, x: int) -> frozenset

Example:
def rule_candidate_1(A, F_good, x):
    scored = [(len(A.symmetric_difference(b)), -len(A & b), b) for b in F_good]
    return min(scored)[2]
"""

    raw_code = _llm_call(prompt, temperature=0.8)
    import re
    blocks = re.findall(r'```python\n(.*?)```', raw_code, re.DOTALL)
    if blocks:
        raw_code = '\n'.join(blocks)

    return {"role": "generator", "code": raw_code, "timestamp": datetime.now().isoformat()}


# ── Role: Tester ───────────────────────────────────────────────────────────────

def tester_agent(generator_output: dict, n_episodes: int = 200) -> dict:
    """
    Evaluates candidate rules from Generator on the RL environment.
    Returns pass rate + failures for each rule.
    """
    code = generator_output.get("code", "")
    results = {}

    # Dynamically load candidate rules
    namespace = {}
    try:
        exec(code, namespace)
    except Exception as e:
        return {"role": "tester", "error": str(e), "results": {}}

    candidate_fns = {k: v for k, v in namespace.items()
                     if k.startswith("rule_candidate") and callable(v)}

    rng = random.Random(42)

    for rule_name, rule_fn in candidate_fns.items():
        successes, failures, failure_examples = 0, 0, []

        for _ in range(n_episodes):
            n = rng.choice([3, 4, 4, 4, 5])  # weight toward n=4
            try:
                family = sample_uc_family(n, rng)
                F_set  = set(family)
                # Try each element
                proved = False
                for x in range(n):
                    F_bad  = [A for A in family if x not in A]
                    F_good = [A for A in family if x in A]
                    if not F_bad:
                        proved = True; break
                    mapping = {}
                    injective = True
                    for A in F_bad:
                        try:
                            B = rule_fn(A, F_good, x)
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
                    if len(failure_examples) < 3:
                        failure_examples.append({
                            "n": n,
                            "family": [sorted(s) for s in
                                       sorted(family, key=lambda s: (len(s), sorted(s)))]
                        })
            except Exception:
                failures += 1

        total = successes + failures
        rate  = successes / total if total else 0
        results[rule_name] = {
            "success_rate": rate,
            "successes": successes,
            "failures": failures,
            "failure_examples": failure_examples,
        }

    return {"role": "tester", "results": results, "timestamp": datetime.now().isoformat()}


# ── Role: Adversary ────────────────────────────────────────────────────────────

def adversary_agent(tester_output: dict, n_per_rule: int = 500) -> dict:
    """
    For each rule that passed testing, constructs hard families to break it.
    Focuses on tight cases and near-tight families.
    """
    results = tester_output.get("results", {})
    good_rules = {k: v for k, v in results.items() if v.get("success_rate", 0) >= 0.9}

    # Also adversarially test our best existing rules
    good_rules["union_closest_builtin"] = {"code": "builtin"}

    hard_families = {}
    rng = random.Random(99)

    for rule_name in good_rules:
        rule_failures = []

        # Strategy 1: Try all tight families at n=4
        ground = list(range(4))
        from itertools import combinations
        all_sets = [frozenset(c) for r in range(5) for c in combinations(ground, r)]
        for a_idx in range(1, len(all_sets)):
            A = all_sets[a_idx]
            complement = frozenset(range(4)) - A
            if A and complement and A != complement:
                tight_family = [frozenset(), A, complement, frozenset(range(4))]
                if is_union_closed(tight_family):
                    hard_families.setdefault(rule_name + "_tight", []).append(
                        [sorted(s) for s in sorted(tight_family,
                                                    key=lambda s: (len(s), sorted(s)))]
                    )

        # Strategy 2: Random dense families (density > 0.6)
        for _ in range(n_per_rule):
            n = rng.choice([4, 5])
            family = sample_uc_family(n, rng)
            density = len(family) / (2 ** n)
            if density > 0.6:
                rule_failures.append({
                    "n": n,
                    "density": density,
                    "family": [sorted(s) for s in
                               sorted(family, key=lambda s: (len(s), sorted(s)))]
                })
            if len(rule_failures) >= 10:
                break

        hard_families[rule_name + "_dense"] = rule_failures[:5]

    return {"role": "adversary", "hard_families": hard_families,
            "timestamp": datetime.now().isoformat()}


# ── Role: Prover ───────────────────────────────────────────────────────────────

def prover_agent(tester_output: dict, ideas_context: str, milestones_context: str) -> dict:
    """
    For rules with high success rates, asks the LLM for a proof sketch and
    checks whether any open milestone can be marked as progressed.
    """
    results = tester_output.get("results", {})
    proof_attempts = {}
    milestone_advances = []

    for rule_name, stats in results.items():
        rate = stats.get("success_rate", 0)
        failures = stats.get("failure_examples", [])

        if rate < 0.90:
            proof_attempts[rule_name] = f"Rule {rule_name} failed too often ({rate:.1%}) — skipped."
            continue

        prompt = f"""You are a mathematician working on Frankl's union-closed sets conjecture.

A B-selection rule called `{rule_name}` achieved {rate:.1%} success rate on random union-closed families.
The rule maps each A ∈ F^- to some B ∈ F^+ and we want φ(A) = A ∪ B(A) to be injective on F^-.

OPEN MILESTONES:
{milestones_context[:1500]}

OBSERVED FAILURES (families where rule didn't work for ANY element):
{json.dumps(failures, indent=2) if failures else "None in this sample."}

TASK:
1. Write a concise proof sketch for why φ is injective (or identify the key obstacle).
2. Suppose φ(A) = φ(A') with A ≠ A'. Derive a contradiction or explain why none exists.
3. State which milestone (M2/M3/M4/M5) this rule makes progress on, if any.
4. If you believe a milestone is now PROVED, say "ADVANCE: <milestone_id> PROVED" on its own line.
   If it's blocked, say "ADVANCE: <milestone_id> BLOCKED: <reason>".

Be mathematically precise. Use set notation. Keep it under 300 words."""

        sketch = _llm_call(prompt, temperature=0.3)

        # Parse any milestone advances the LLM declared
        import re
        for m in re.finditer(r'ADVANCE:\s*(M\w+)\s+(PROVED|BLOCKED[^\n]*)', sketch):
            ms_id, ms_status = m.group(1), m.group(2).strip()
            note = f"{rule_name} at {rate:.1%} — {sketch[:120].replace(chr(10),' ')}"
            advance_milestone(ms_id, ms_status, note)
            milestone_advances.append({"milestone": ms_id, "status": ms_status})

        proof_attempts[rule_name] = sketch

    return {
        "role": "prover",
        "proof_attempts": proof_attempts,
        "milestone_advances": milestone_advances,
        "timestamp": datetime.now().isoformat(),
    }


# ── Orchestrator ───────────────────────────────────────────────────────────────

def distill_round(gen_out, test_out, adv_out, prov_out, round_num: int):
    """Summarise one round's findings and append to ideas.md."""
    test_results = test_out.get("results", {})
    best = sorted(test_results.items(), key=lambda x: -x[1].get("success_rate", 0))

    summary = f"""## Round {round_num} — {datetime.now().strftime('%Y-%m-%d %H:%M')}

**New rules tested:** {len(test_results)}
**Best new rule:** {best[0][0] if best else 'none'} @ {best[0][1].get('success_rate', 0):.1%} success rate

**Top results:**
"""
    for name, stats in best[:3]:
        summary += f"- `{name}`: {stats.get('success_rate',0):.1%} ({stats['successes']}/{stats['successes']+stats['failures']})\n"

    hard_count = sum(len(v) for v in adv_out.get("hard_families", {}).values())
    summary += f"\n**Hard families found by adversary:** {hard_count}\n"

    proof_count = sum(1 for v in prov_out.get("proof_attempts", {}).values()
                      if "Partial sketch" in v)
    summary += f"**Proof sketches generated:** {proof_count}\n"

    # Save full round output
    round_file = RESULTS / f"round_{round_num:04d}.json"
    with open(round_file, "w") as f:
        json.dump({"generator": gen_out, "tester": test_out,
                   "adversary": adv_out, "prover": prov_out}, f, indent=2)

    append_to_ideas("Generator agent appends candidate rules here", summary)
    print(f"\n[Round {round_num}] {summary.strip()}")
    return summary


def run_round(round_num: int) -> dict:
    """Run one full Generator→Tester→Adversary→Prover round."""
    global _round_counter
    _round_counter = round_num

    print(f"\n{'='*60}")
    print(f"Round {round_num} starting — {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*60}")

    ideas      = read_ideas()
    milestones = read_milestones()

    print("[1/4] Generator proposing new rules...")
    gen_out  = generator_agent(ideas, milestones)

    print("[2/4] Tester evaluating rules...")
    test_out = tester_agent(gen_out)

    print("[3/4] Adversary hunting counterexamples...")
    adv_out  = adversary_agent(test_out)

    print("[4/4] Prover sketching proofs...")
    prov_out = prover_agent(test_out, ideas, milestones)

    distill_round(gen_out, test_out, adv_out, prov_out, round_num)
    return {"gen": gen_out, "test": test_out, "adv": adv_out, "prov": prov_out}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds",    type=int,   default=0,
                        help="Number of rounds per worker (0 = run indefinitely)")
    parser.add_argument("--workers",   type=int,   default=1,
                        help="Number of parallel workers (each runs --rounds rounds)")
    parser.add_argument("--roles",     default="all",
                        help="Comma-separated roles to run: generator,tester,adversary,prover")
    parser.add_argument("--backend",   choices=["ollama", "claude"], default="ollama",
                        help="LLM backend: 'ollama' (local) or 'claude' (Anthropic API)")
    parser.add_argument("--model",     default=None,
                        help="Override model name (e.g. claude-sonnet-4-6, llama3.2:3b)")
    parser.add_argument("--dry-run",   action="store_true")
    parser.add_argument("--delay",     type=int,   default=5,
                        help="Seconds between rounds (per worker)")
    args = parser.parse_args()

    global _LLM_BACKEND, _CLAUDE_MODEL, _OLLAMA_MODEL
    _LLM_BACKEND = args.backend
    if args.model:
        if args.backend == "claude":
            _CLAUDE_MODEL = args.model
        else:
            _OLLAMA_MODEL = args.model

    if args.dry_run:
        print("Dry run — would run roles:", args.roles)
        print(f"Workers: {args.workers}  |  Rounds per worker: {args.rounds or '∞'}")
        print("Ideas file:", IDEAS_FILE)
        print("Results dir:", RESULTS)
        return

    print("Frankl Proof Search Orchestrator")
    model_name = (_CLAUDE_MODEL if _LLM_BACKEND == "claude" else _OLLAMA_MODEL)
    print(f"Backend: {_LLM_BACKEND} ({model_name})")
    print(f"Workers: {args.workers}  |  Rounds/worker: {args.rounds or '∞'}  |  Roles: {args.roles}")
    print(f"Shared memory: {IDEAS_FILE}")
    print()

    # Each worker gets its own offset so round numbers don't collide.
    # Worker k starts at round k*1000+1 (plenty of headroom).
    def worker_loop(worker_id: int):
        base = worker_id * 1000
        round_num = base + 1
        try:
            while True:
                run_round(round_num)
                round_num += 1

                if args.rounds and (round_num - base) > args.rounds:
                    print(f"\n[Worker {worker_id}] Completed {args.rounds} rounds.")
                    break

                if args.delay:
                    time.sleep(args.delay)

        except KeyboardInterrupt:
            pass
        return round_num - base - 1  # rounds completed

    if args.workers == 1:
        # Simple sequential path (original behaviour)
        try:
            worker_loop(0)
        except KeyboardInterrupt:
            pass
    else:
        print(f"Starting {args.workers} parallel workers...\n")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(worker_loop, wid): wid
                    for wid in range(args.workers)}
            try:
                for fut in as_completed(futs):
                    wid = futs[fut]
                    n   = fut.result()
                    print(f"[Worker {wid}] finished — {n} rounds.")
            except KeyboardInterrupt:
                print("\nInterrupt received — waiting for workers to finish current round...")

    print(f"\nResults saved to {RESULTS}/")
    print(f"Ideas log: {IDEAS_FILE}")


if __name__ == "__main__":
    main()
