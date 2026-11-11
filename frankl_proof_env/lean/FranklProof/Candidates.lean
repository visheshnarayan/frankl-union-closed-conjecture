/-
FranklProof.Candidates
======================
Formal statements for the five candidate B-selection rules under investigation.

Each proposition asserts that the map φ(A) = A ∪ B(A) has its image in F
(union-closure gives this for free) and states the injectivity conjecture
(marked sorry — the goal of the proof search pipeline).

Rules:
  union_closest        — pick B ∈ F⁺ minimising |A △ B|          (96.2% empirical)
  union_superset_pref  — pick smallest B ∈ F⁺ with A ⊆ B         (91.6%)
  union_disjoint_pref  — pick B ∈ F⁺ with A ∩ B minimal          (86.8%)
  union_max            — pick B ∈ F⁺ of maximum cardinality       (40.0%, likely false)
  union_random         — pick any B ∈ F⁺ (baseline)               (76.6%)

Status: all injectivity claims are open (sorry'd) except the trivial image claim.
-/

import FranklProof.Injection
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice

namespace Frankl

variable {α : Type*} [DecidableEq α] [Fintype α]

/-! ## Helper: image lies in F -/

/-- For ANY B ∈ FGood F x and A ∈ FBad F x, A ∪ B ∈ F (by union-closure). -/
lemma union_image_in_family
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F)
    (A : Finset α) (hA : A ∈ FBad F x)
    (B : Finset α) (hB : B ∈ FGood F x) :
    A ∪ B ∈ F := by
  apply hUC
  · exact FBad_subset F x hA
  · exact FGood_subset F x hB

/-! ## union_closest -/

/-- union_closest selects the B ∈ FGood minimising symmetric difference |A △ B|.
    Tie-breaking by smallest B (lexicographic on Finset). -/
noncomputable def unionClosestB
    (A : Finset α) (F_good : SetFamily α) (_ : α) : Finset α :=
  if h : F_good.Nonempty then
    F_good.minBy (fun B => (A.symmDiff B).card) h.choose_spec
  else ∅

-- The image lands in F.
theorem union_closest_map_in_family
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F)
    (hNE : (FGood F x).Nonempty) :
    ∀ A ∈ FBad F x, A ∪ unionClosestB A (FGood F x) x ∈ F := by
  intro A hA
  apply union_image_in_family F x hUC A hA
  simp [unionClosestB, hNE]
  exact Finset.minBy_mem _ _ _

-- **OPEN (Milestone M2/M3)**: union_closest is injective on F⁻.
theorem union_closest_injective
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F) :
    ∀ A ∈ FBad F x, ∀ A' ∈ FBad F x,
      A ∪ unionClosestB A (FGood F x) x =
      A' ∪ unionClosestB A' (FGood F x) x → A = A' := by
  sorry -- Open: Milestone M3 (96.2% empirical pass rate)

/-! ## union_superset_pref -/

/-- union_superset_pref selects the smallest B ∈ FGood with A ⊆ B.
    Falls back to the arbitrary minimum of FGood if no superset exists. -/
noncomputable def unionSupersetPrefB
    (A : Finset α) (F_good : SetFamily α) (_ : α) : Finset α :=
  if h : F_good.Nonempty then
    let supersets := F_good.filter (fun B => A ⊆ B)
    if hs : supersets.Nonempty then
      supersets.min' hs
    else
      F_good.min' h
  else ∅

-- The image lands in F.
theorem union_superset_pref_map_in_family
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F)
    (hNE : (FGood F x).Nonempty) :
    ∀ A ∈ FBad F x, A ∪ unionSupersetPrefB A (FGood F x) x ∈ F := by
  intro A hA
  apply union_image_in_family F x hUC A hA
  simp [unionSupersetPrefB, hNE]
  split_ifs with hs
  · exact Finset.mem_of_mem_filter _ (Finset.min'_mem _ hs)
  · exact Finset.min'_mem _ hNE

-- **OPEN (Milestone M2b)**: union_superset_pref is injective on F⁻ when |F⁺| ≥ 2.
theorem union_superset_pref_injective
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F) :
    ∀ A ∈ FBad F x, ∀ A' ∈ FBad F x,
      A ∪ unionSupersetPrefB A (FGood F x) x =
      A' ∪ unionSupersetPrefB A' (FGood F x) x → A = A' := by
  sorry -- Open: Milestone M2b

/-! ## union_disjoint_pref -/

/-- union_disjoint_pref selects B ∈ FGood minimising |A ∩ B|.
    Tie-breaks by smallest B cardinality. -/
noncomputable def unionDisjointPrefB
    (A : Finset α) (F_good : SetFamily α) (_ : α) : Finset α :=
  if h : F_good.Nonempty then
    F_good.minBy (fun B => (A ∩ B).card) h.choose_spec
  else ∅

-- The image lands in F.
theorem union_disjoint_pref_map_in_family
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F)
    (hNE : (FGood F x).Nonempty) :
    ∀ A ∈ FBad F x, A ∪ unionDisjointPrefB A (FGood F x) x ∈ F := by
  intro A hA
  apply union_image_in_family F x hUC A hA
  simp [unionDisjointPrefB, hNE]
  exact Finset.minBy_mem _ _ _

-- **OPEN**: union_disjoint_pref is injective on F⁻.
theorem union_disjoint_pref_injective
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F) :
    ∀ A ∈ FBad F x, ∀ A' ∈ FBad F x,
      A ∪ unionDisjointPrefB A (FGood F x) x =
      A' ∪ unionDisjointPrefB A' (FGood F x) x → A = A' := by
  sorry -- Open: needs structural analysis

/-! ## union_max -/

/-- union_max selects the B ∈ FGood of maximum cardinality. -/
noncomputable def unionMaxB
    (A : Finset α) (F_good : SetFamily α) (_ : α) : Finset α :=
  if h : F_good.Nonempty then
    F_good.maxBy (fun B => B.card) h.choose_spec
  else ∅

-- The image lands in F.
theorem union_max_map_in_family
    (F : SetFamily α) (x : α)
    (hUC : IsUnionClosed F)
    (hNE : (FGood F x).Nonempty) :
    ∀ A ∈ FBad F x, A ∪ unionMaxB A (FGood F x) x ∈ F := by
  intro A hA
  apply union_image_in_family F x hUC A hA
  simp [unionMaxB, hNE]
  exact Finset.maxBy_mem _ _ _

-- **LIKELY FALSE** (40% empirical pass rate): union_max is not universally injective.
-- Counterexample: F = {∅, {x}, {y}, {x,y}}, element x.
-- F⁻ = {∅, {y}}, F⁺ = {{x}, {x,y}}. Max B = {x,y}.
-- φ(∅) = {x,y}, φ({y}) = {y}∪{x,y} = {x,y}. Collision!
theorem union_max_not_injective_example : ∃ (F : SetFamily (Fin 2)) (x : Fin 2),
    ∃ A ∈ FBad F x, ∃ A' ∈ FBad F x, A ≠ A' ∧
      A ∪ unionMaxB A (FGood F x) x = A' ∪ unionMaxB A' (FGood F x) x := by
  sorry -- Counterexample exists, formalisation deferred

/-! ## Composite rule (Milestone M5) -/

/-- The composite rule: try union_closest; if it would cause a collision,
    fall back to union_superset_pref; if still a collision, use union_disjoint_pref.
    This is an *adaptive* rule that checks injectivity dynamically.

    Status: OPEN (depends on M3 + M4b characterising when union_closest fails) -/
noncomputable def compositeRuleB
    (A : Finset α) (F_good : SetFamily α) (x : α)
    -- The current partial mapping (A' already processed → φ(A'))
    (mapping : Finset α → Option (Finset α)) : Finset α :=
  let b1 := unionClosestB A F_good x
  let img1 := A ∪ b1
  match mapping img1 with
  | none => b1  -- no collision, use union_closest
  | some _ =>   -- collision, try union_superset_pref
    let b2 := unionSupersetPrefB A F_good x
    let img2 := A ∪ b2
    match mapping img2 with
    | none => b2
    | some _ => unionDisjointPrefB A F_good x  -- last resort

end Frankl
