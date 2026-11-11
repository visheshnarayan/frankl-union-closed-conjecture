# Frankl Proof Milestones

Each milestone is a formal mathematical claim that builds toward the full conjecture.
Agents mark milestones as OPEN → IN_PROGRESS → PROVED/BLOCKED.
A proved milestone unlocks the next level. Blocked milestones need a new approach.

---

## Milestone Chain (injection paradigm)

```
M0 ─→ M1 ─→ M2 ─→ M3 ─→ M4 ─→ M5 ─→ M6
              ↑         ↑
             M2b       M4b (parallel tracks)
```

---

### M0 — Injection framework is sufficient
**Claim:** If there exists an injective φ: F^- → F^+ of the form A↦A∪B(A) with B(A)∈F^+,
then element x appears in ≥ |F|/2 sets.
**Status:** PROVED (mathematical argument, no Lean yet)
**Proof:** Injectivity gives |F^+| ≥ |F^-|, so |F^+| ≥ |F|/2. □
**Unlocks:** M1, M2

---

### M1 — Singleton case via injection
**Claim:** When {x} ∈ F, the map A ↦ A∪{x} is injective on F^-.
**Status:** PROVED (folklore)
**Proof:** A∪{x} = A'∪{x} and x∉A,A' implies A=A'. □
**Unlocks:** M2

---

### M2 — union_closest works for n=3
**Claim:** For every nontrivial union-closed family on [3], there exists x such that
the union_closest rule produces an injective map.
**Status:** OPEN
**Approach:** 90 families total — could verify exhaustively or prove structurally.
**Agent assigned:** Tester
**Progress notes:**
<!-- Agents append progress here -->

---

### M2b — union_superset_pref works for families with |F^+| > 1
**Claim:** When |F^+| ≥ 2 and there exists B∈F^+ with B⊇A for some A∈F^-,
union_superset_pref is injective.
**Status:** OPEN
**Approach:** When superset exists, image strictly grows. Analyze when two A's map to same image.
**Agent assigned:** Prover
**Progress notes:**
<!-- Agents append progress here -->

---

### M3 — union_closest works for all n=4 families
**Claim:** For every nontrivial union-closed family on [4], there exists x such that
the union_closest rule produces an injective map.
**Status:** IN_PROGRESS (96.2% empirically, ~15 failures unknown)
**Approach:** Find the ~3.8% failure families, understand their structure, patch with M2b.
**Agent assigned:** Adversary + Generator
**Progress notes:**
<!-- Agents append progress here -->
- Round 1 (2026-11-11): LLM generated 3 tie-breaking variants of union_closest — all hit 100% on 200 episodes (n=3,4,5). Candidates: (1) argmin|A△B|, tie-break -|A∩B|; (2) argmin|A△B|, tie-break (|A∩B|,|B-A|); (3) adaptive score. Need larger-scale test to confirm vs 96.2% baseline.

---

### M4 — Tight cases handled by composition
**Claim:** For the 15 tight cases at n=4 ({∅,A,[4]\A,[4]} and P([4])),
some rule from the catalogue is injective.
**Status:** OPEN
**Note:** Tight cases are maximally symmetric — element frequencies are equal,
so rule must work without frequency signal.
**Agent assigned:** Prover
**Progress notes:**
<!-- Agents append progress here -->

---

### M4b — Structural lemma: when union_closest fails
**Claim:** Characterize exactly the families where union_closest is not injective.
(Conjecture: failures occur only when two A,A'∈F^- have |A△B|=|A'△B| for all B∈F^+)
**Status:** OPEN
**Approach:** Mine adversary failures, find pattern.
**Agent assigned:** Adversary
**Progress notes:**
<!-- Agents append progress here -->

---

### M5 — Composite rule covers all n=4
**Claim:** The rule "try union_closest; if collision, fall back to union_superset_pref;
if still collision, try union_disjoint_pref" is injective for all n=4 families.
**Status:** OPEN — depends on M3+M4b
**Approach:** Once we know union_closest failure structure, patch with second rule.
**Agent assigned:** Generator
**Progress notes:**
<!-- Agents append progress here -->

---

### M6 — Universal rule for all n (full conjecture)
**Claim:** There exists a B-selection rule that is injective for every nontrivial
union-closed family on any ground set.
**Status:** OPEN — the conjecture itself
**Approach:** If M5 generalizes to arbitrary n, this is proved.
**Note:** Proving M5 for all n requires either induction on n or a Lean formalization.
**Agent assigned:** Prover (long-term)
**Progress notes:**
<!-- Agents append progress here -->

---

## How Agents Use This File

1. **Pick the lowest OPEN milestone** as your current target
2. **Mark it IN_PROGRESS** when you start working on it
3. **Append proof attempts, partial results, or failure analysis** to its Progress notes
4. **Mark PROVED** if you have a complete argument (even informal)
5. **Mark BLOCKED** if you've found a structural obstacle — describe it clearly
6. A BLOCKED milestone should spawn a new M4b-style sub-milestone to characterize the obstacle

## Milestone Log

| Time | Agent | Milestone | Action |
|------|-------|-----------|--------|
| seed | — | M0 | PROVED (seed) |
| seed | — | M1 | PROVED (seed) |
| 2026-11-11 | Orchestrator R1 | M3 | Generator found 3 tie-break variants of union_closest, all 100% on 200ep |
