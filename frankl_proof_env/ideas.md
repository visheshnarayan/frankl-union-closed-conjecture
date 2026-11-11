# Frankl Proof Search — Shared Agent Memory

This file is read and written by all agents in the proof search loop.
Each agent appends its findings. The orchestrator distills after each round.

---

## Known Facts (seed)

- Conjecture: every nontrivial union-closed family has an element in ≥ 1/2 of sets
- Reduction: suffices to find injective φ: F^- → F^+ of the form A ↦ A∪B(A)
- Known strategies (penalised): singleton_injection, union_min (Nagel fiber)
- Best empirical rules so far: union_closest (96.2%), union_superset_pref (91.6%)
- Tight cases: always {∅, A, [n]\A, [n]} or P([n]) — maximally symmetric
- Tight cases are the hardest: element frequencies are exactly equal

## Open Questions

- Q1: Does union_closest always produce injective φ? (96.2% but not 100%)
- Q2: What structural property of a family makes union_closest fail?
- Q3: Can a *combination* of rules cover all cases union_closest misses?
- Q4: Is there a single closed-form B(A, F, x) that works universally?
- Q5: Can Gilmer's entropy bound be lifted to a full proof via this paradigm?

## Candidate Rules Under Investigation

| Rule | Empirical rate | Lean proof status | Notes |
|------|---------------|-------------------|-------|
| union_closest | 96.2% | not attempted | best single rule |
| union_superset_pref | 91.6% | not attempted | structurally clean |
| union_disjoint_pref | 86.8% | not attempted | |
| union_random | 76.6% | — | baseline |
| union_max | 40.0% | likely false | too coarse |

## New Rule Ideas (agents append here)

## Round 1 — 2026-11-11 13:19

**New rules tested:** 3
**Best new rule:** rule_candidate_1 @ 100.0% success rate

**Top results:**
- `rule_candidate_1`: 100.0% (200/200)
- `rule_candidate_2`: 100.0% (200/200)
- `rule_candidate_3`: 100.0% (200/200)

**Hard families found by adversary:** 76
**Proof sketches generated:** 3


<!-- Generator agent appends candidate rules here -->

## Counterexamples Found (agents append here)

<!-- Adversary agent appends families that break candidate rules -->

## Proof Attempts (agents append here)

<!-- Prover agent appends Lean proof attempts, partial progress, dead ends -->

## Distilled Insights (orchestrator updates after each round)

<!-- Orchestrator summarises what's been learned each iteration -->
