"""
rule_formalizer.py — Convert Python B-selection rules to Lean 4 propositions.

Given a rule name from RULES (rl_env.py), generates:
1. The Lean proposition to prove (as a string)
2. A Lean function implementing the rule
3. The full theorem statement with proof scaffold

The Lean propositions are designed to match the definitions in
FranklProof/Candidates.lean.  Each proposition asserts the injectivity of
the map  φ(A) = A ∪ bSelection_<rule>(A, F_good)  on {A ∈ F | x ∉ A}.
"""

from __future__ import annotations

import os
import sys

# Allow importing rl_env from the parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from rl_env import RULES  # type: ignore
except ImportError:
    # Fallback: mirror the RULES list from rl_env.py so this file is
    # self-contained even without the parent module on the path.
    RULES = [
        "union_min",           # 0 — Nagel-style (K2, penalised)
        "union_max",           # 1
        "union_closest",       # 2
        "union_disjoint_pref", # 3
        "union_superset_pref", # 4
        "union_random",        # 5
        "singleton_injection", # 6 — K1, penalised
    ]


# ── Known-false rules ─────────────────────────────────────────────────────────

# union_max fails to be injective in roughly 60% of small test families
# (n=4, random UC families).  The random-agent baseline in rl_env.py records
# ~40% success for union_max, far below rules like union_closest (~75%).
# Intuitively: mapping every A to A ∪ (largest set in F_good) collapses
# many distinct A's to the same large image, destroying injectivity.
# We therefore skip attempting a formal Lean proof for this rule.
KNOWN_FALSE_RULES: set[str] = {"union_max"}

# Rules that correspond to previously known strategies (penalised in rl_env)
KNOWN_STRATEGY_RULES: set[str] = {"union_min", "singleton_injection"}

# Candidate rules whose injectivity is non-trivially open
CANDIDATE_RULES: list[str] = [
    r for r in RULES
    if r not in KNOWN_FALSE_RULES and r not in KNOWN_STRATEGY_RULES
    and r != "union_random"          # random is non-deterministic; skip
]


# ── Lean preamble / helpers ───────────────────────────────────────────────────

_LEAN_HEADER = """\
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Lattice
import FranklProof.Candidates

open Finset
"""

_TYPE_SIG = (
    "{α : Type*} [Fintype α] [DecidableEq α] "
    "(F : Finset (Finset α)) (huc : IsUnionClosed F) (x : α) "
    "(hgood : (F.filter (x ∈ ·)).Nonempty)"
)


# ── B-selection function templates ───────────────────────────────────────────

# Each template is a Lean 4 noncomputable def that given a set A and the
# "good" subfamily F_good = F.filter (x ∈ ·) returns the chosen B.
# The image of the full map is then  A ∪ bSelection_<rule> A F_good.

_FUNCTION_TEMPLATES: dict[str, str] = {
    "union_min": """\
/-- Nagel-style min-fiber: choose the smallest set in F_good. -/
noncomputable def bSelectionMin
    {α : Type*} [Fintype α] [DecidableEq α]
    (A : Finset α) (F_good : Finset (Finset α)) (h : F_good.Nonempty) :
    Finset α :=
  F_good.min' h (· ≤ · )
  -- (uses the lexicographic / cardinality order on Finset; see Candidates.lean)
""",

    "union_max": """\
/-- Max-fiber: choose the largest set in F_good. -/
noncomputable def bSelectionMax
    {α : Type*} [Fintype α] [DecidableEq α]
    (A : Finset α) (F_good : Finset (Finset α)) (h : F_good.Nonempty) :
    Finset α :=
  F_good.max' h (· ≤ · )
""",

    "union_closest": """\
/-- Closest-fiber: choose B ∈ F_good minimising |A △ B| (symmetric difference). -/
noncomputable def bSelectionClosest
    {α : Type*} [Fintype α] [DecidableEq α]
    (A : Finset α) (F_good : Finset (Finset α)) (h : F_good.Nonempty) :
    Finset α :=
  F_good.argmin (fun B => (A.symmDiff B).card) h
""",

    "union_disjoint_pref": """\
/-- Disjoint-preference fiber:
    prefer B ∈ F_good with A ∩ B = ∅; fall back to smallest. -/
noncomputable def bSelectionDisjointPref
    {α : Type*} [Fintype α] [DecidableEq α]
    (A : Finset α) (F_good : Finset (Finset α)) (h : F_good.Nonempty) :
    Finset α :=
  let disj := F_good.filter (fun B => Disjoint A B)
  if hd : disj.Nonempty then
    disj.min' hd (· ≤ · )
  else
    F_good.min' h (· ≤ · )
""",

    "union_superset_pref": """\
/-- Superset-preference fiber:
    prefer B ∈ F_good with A ⊆ B; fall back to smallest. -/
noncomputable def bSelectionSupersetPref
    {α : Type*} [Fintype α] [DecidableEq α]
    (A : Finset α) (F_good : Finset (Finset α)) (h : F_good.Nonempty) :
    Finset α :=
  let supers := F_good.filter (fun B => A ⊆ B)
  if hs : supers.Nonempty then
    supers.min' hs (· ≤ · )
  else
    F_good.min' h (· ≤ · )
""",

    "singleton_injection": """\
/-- K1 singleton injection: choose {x} (only valid when {x} ∈ F). -/
noncomputable def bSelectionSingleton
    {α : Type*} [Fintype α] [DecidableEq α]
    (x : α) (A : Finset α) (F_good : Finset (Finset α)) : Finset α :=
  {x}
""",
}

# Lean theorem name for each rule
_THEOREM_NAMES: dict[str, str] = {
    "union_min":           "union_min_injective",
    "union_max":           "union_max_injective",
    "union_closest":       "union_closest_injective",
    "union_disjoint_pref": "union_disjoint_pref_injective",
    "union_superset_pref": "union_superset_pref_injective",
    "singleton_injection": "singleton_injection_injective",
}

# Lean selection function name for each rule
_SEL_FN: dict[str, str] = {
    "union_min":           "bSelectionMin A F_good (F.filter_nonempty_iff.mpr hgood)",
    "union_max":           "bSelectionMax A F_good (F.filter_nonempty_iff.mpr hgood)",
    "union_closest":       "bSelectionClosest A F_good (F.filter_nonempty_iff.mpr hgood)",
    "union_disjoint_pref": "bSelectionDisjointPref A F_good (F.filter_nonempty_iff.mpr hgood)",
    "union_superset_pref": "bSelectionSupersetPref A F_good (F.filter_nonempty_iff.mpr hgood)",
    "singleton_injection": "bSelectionSingleton x A F_good",
}


# ── Core API functions ────────────────────────────────────────────────────────

def rule_to_lean_prop(rule_name: str, n_hint: int = 4) -> str:
    """
    Return the Lean 4 proposition (as a string) asserting that the injection
    map  φ(A) = A ∪ B_rule(A)  is injective on {A ∈ F | x ∉ A}.

    Parameters
    ----------
    rule_name : str
        One of the names in RULES (e.g. "union_closest").
    n_hint : int
        Informational only; the returned proposition is fully general over α.
        Included in the docstring comment for context.

    Returns
    -------
    str
        A Lean 4 proposition string suitable for passing to LeanProofEnv.
    """
    if rule_name not in _THEOREM_NAMES:
        raise ValueError(
            f"Unknown rule {rule_name!r}.  "
            f"Must be one of: {list(_THEOREM_NAMES.keys())}"
        )

    thm_name = _THEOREM_NAMES[rule_name]
    sel_fn   = _SEL_FN[rule_name]
    # Build the map lambda
    map_lambda = f"fun A => A ∪ {sel_fn}"

    prop = (
        f"-- Proposition for rule '{rule_name}' (n_hint={n_hint})\n"
        f"-- φ(A) = A ∪ bSelection_<rule>(A, F_good) is injective on F_bad\n"
        f"theorem {thm_name} {_TYPE_SIG} :\n"
        f"    Set.InjOn ({map_lambda})\n"
        f"              {{A ∈ F | x ∉ A}}"
    )
    return prop


def rule_to_lean_function(rule_name: str) -> str:
    """
    Return a Lean 4 ``noncomputable def`` implementing the B-selection rule.

    Parameters
    ----------
    rule_name : str
        One of the names in RULES.

    Returns
    -------
    str
        A self-contained Lean 4 definition string.
    """
    if rule_name not in _FUNCTION_TEMPLATES:
        raise ValueError(
            f"Unknown rule {rule_name!r}.  "
            f"Must be one of: {list(_FUNCTION_TEMPLATES.keys())}"
        )
    return _FUNCTION_TEMPLATES[rule_name]


def generate_proof_scaffold(rule_name: str) -> str:
    """
    Return a full Lean 4 file (as a string) for the given rule, containing:
      - required imports
      - the bSelection function definition
      - the injectivity theorem with ``sorry`` placeholder

    The resulting string can be written to a ``.lean`` file or passed
    directly to ``LeanProofEnv.load_goal()`` for interactive proof search.

    Parameters
    ----------
    rule_name : str
        One of the names in RULES.

    Returns
    -------
    str
        Complete Lean 4 source ready to load.
    """
    if rule_name not in _THEOREM_NAMES:
        raise ValueError(
            f"Unknown rule {rule_name!r}.  "
            f"Must be one of: {list(_THEOREM_NAMES.keys())}"
        )

    fn_body   = rule_to_lean_function(rule_name)
    prop_body = rule_to_lean_prop(rule_name)
    # Strip the comment lines from prop for the theorem body
    thm_lines = [
        line for line in prop_body.splitlines()
        if not line.startswith("--")
    ]
    thm_body = "\n".join(thm_lines).strip()

    scaffold = (
        f"{_LEAN_HEADER}\n"
        f"-- Auto-generated scaffold for rule: {rule_name}\n"
        f"-- Edit the `sorry` below to supply an actual proof.\n\n"
        f"{fn_body}\n"
        f"{thm_body} := by\n"
        f"  sorry\n"
    )
    return scaffold


def all_candidate_propositions() -> dict[str, str]:
    """
    Return propositions for all 5 non-known-rule candidates.

    Excludes:
      - ``union_min``        (known strategy K2 / Nagel)
      - ``singleton_injection`` (known strategy K1)
      - ``union_max``        (KNOWN_FALSE_RULES — ~40% success, not worth proving)
      - ``union_random``     (non-deterministic; no well-defined proposition)

    Returns
    -------
    dict[str, str]
        Mapping from rule name to Lean proposition string.
    """
    return {r: rule_to_lean_prop(r) for r in CANDIDATE_RULES}


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap

    print("=" * 70)
    print("rule_formalizer.py — Lean 4 proposition generator")
    print("=" * 70)

    print(f"\nAll RULES from rl_env.py: {RULES}")
    print(f"KNOWN_FALSE_RULES:        {KNOWN_FALSE_RULES}")
    print(f"KNOWN_STRATEGY_RULES:     {KNOWN_STRATEGY_RULES}")
    print(f"Candidate rules:          {CANDIDATE_RULES}")

    # ── Show proposition for each candidate ──────────────────────────────────
    print("\n" + "─" * 70)
    print("Lean propositions for all candidates:")
    print("─" * 70)
    for rule, prop in all_candidate_propositions().items():
        print(f"\n[{rule}]")
        print(textwrap.indent(prop, "  "))

    # ── Show a full scaffold for union_closest ────────────────────────────────
    print("\n" + "─" * 70)
    print("Full proof scaffold for 'union_closest':")
    print("─" * 70)
    scaffold = generate_proof_scaffold("union_closest")
    print(scaffold)

    # ── Show the Lean function for union_disjoint_pref ────────────────────────
    print("─" * 70)
    print("Lean function for 'union_disjoint_pref':")
    print("─" * 70)
    print(rule_to_lean_function("union_disjoint_pref"))

    # ── Confirm KNOWN_FALSE explanation ──────────────────────────────────────
    print("─" * 70)
    print("KNOWN_FALSE_RULES explanation:")
    print("─" * 70)
    print(
        "  union_max is in KNOWN_FALSE_RULES because the random-agent\n"
        "  baseline (rl_env.run_random_baseline) records only ~40% success\n"
        "  for this rule.  Mapping A → A ∪ (largest set in F_good) tends\n"
        "  to collapse many sets A to the same large image, destroying\n"
        "  injectivity.  No formal Lean proof is attempted for union_max.\n"
    )
