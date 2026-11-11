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

## What Has Been Tried (Literature Survey, Nov 2026)

### Entropy / Information-theory approach (2022–2026)
- **Gilmer (2022, arXiv:2211.11689):** First constant lower bound using Shannon entropy on pairs (A,B)∈F×F.
  Since F is union-closed, A∪B∈F. Entropy inequality forces a popular element. Proved ≥0.01 fraction initially.
- **Alweiss, Huang, Sellke (2022, arXiv:2211.11731):** Improved to (3−√5)/2 ≈ 0.38197 by computer-verifying
  a one-variable inequality conjectured by Gilmer.
- **Chase & Lovett (2022, arXiv:2211.11504):** Independent entropy route, similar ~0.38 bound.
- **Jiang (2026, arXiv:2609.08291) + Costa & Sadhu (2026, arXiv:2610.02295):**
  Proved the entropy method's EXACT ceiling is C* ≈ 0.38289. This is a proven hard wall —
  the single-letter entropy method CANNOT reach 1/2. A new idea is required.
- **Key implication:** The entropy approach is exhausted at ~38%. The injection approach
  (what we are doing) is the main remaining structural path to the full 1/2 bound.

### Structural / lattice approach
- **Frankl (2026, arXiv:2608.25147):** Proved the conjecture for all families of lattice height ≤ 4.
  For height 5: a minimal counterexample must have even cardinality 2t, ≥3 critical elements at
  frequency exactly t, and t ≥ 2^(n-1). The five-cover case is excluded.

### Weighted generalization — DISPROVED
- **Wang (2026, arXiv:2609.25101):** A natural weighted version (Gowers) is FALSE.
  Any proof strategy that works purely through weighted/measure structure cannot prove the conjecture.
  This eliminates a natural class of approaches.

### Computational enumeration
- Proved for ground set ≤ 11 elements (Bošnjak & Marković 2008), ≤ 12 elements (Živković & Vučković ~2012).
- FC-families formally verified in Isabelle/HOL for ≤ 6 elements (Czédli et al., arXiv:1902.08765).
- Lean 4 formalization of a specific averaging lemma (arXiv:2504.13454, 2025).

### Injection / FC-family framework (our approach)
- Czédli et al. (arXiv:1207.3604) formalized the injection paradigm: an FC-family is one where
  every UC family containing it must have a popular element, certified by an injection φ: F^- → F^+.
- **No universal B-selection rule is known.** This is exactly what we are searching for.
- Our RL/agent approach is exploring this space systematically.

---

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


## Round 1001 — 2026-11-11 13:21

**New rules tested:** 3
**Best new rule:** rule_candidate_1 @ 100.0% success rate

**Top results:**
- `rule_candidate_1`: 100.0% (200/200)
- `rule_candidate_3`: 99.5% (199/200)
- `rule_candidate_2`: 42.5% (85/200)

**Hard families found by adversary:** 57
**Proof sketches generated:** 2


## Round 1 — 2026-11-11 13:21

**New rules tested:** 3
**Best new rule:** rule_candidate_1 @ 100.0% success rate

**Top results:**
- `rule_candidate_1`: 100.0% (200/200)
- `rule_candidate_3`: 100.0% (200/200)
- `rule_candidate_2`: 77.5% (155/200)

**Hard families found by adversary:** 57
**Proof sketches generated:** 2


<!-- Generator agent appends candidate rules here -->

## Counterexamples Found (agents append here)

<!-- Adversary agent appends families that break candidate rules -->

## Proof Attempts (agents append here)

<!-- Prover agent appends Lean proof attempts, partial progress, dead ends -->

## Distilled Insights (orchestrator updates after each round)

<!-- Orchestrator summarises what's been learned each iteration -->
