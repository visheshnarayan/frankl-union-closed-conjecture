/-
FranklProof.Basic
=================
Core definitions for formalizing the Frankl union-closed sets conjecture.

The conjecture (Frankl 1979):
  Every finite union-closed family of sets (other than {∅}) has an element
  that belongs to at least half of the sets in the family.

We use the injection paradigm: it suffices to find, for some element x, an
injective map φ : F⁻ → F⁺ of the form A ↦ A ∪ B(A), where
  F⁻ = { S ∈ F | x ∉ S }   (sets NOT containing x, "bad" sets)
  F⁺ = { S ∈ F | x ∈ S }   (sets containing x, "good" sets)
Injectivity gives |F⁺| ≥ |F⁻|, hence |F⁺| ≥ |F| / 2.
-/

import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Lattice
import Mathlib.Data.Finset.Powerset

namespace Frankl

/-! ## Core type alias -/

/-- A set family over type α is a finite collection of finite sets. -/
def SetFamily (α : Type*) [DecidableEq α] := Finset (Finset α)

#check @Frankl.SetFamily

/-! ## Union-closedness -/

/-- A set family is union-closed if for every two sets A, B in the family,
    A ∪ B is also in the family. -/
def IsUnionClosed {α : Type*} [DecidableEq α] (F : SetFamily α) : Prop :=
  ∀ A ∈ F, ∀ B ∈ F, A ∪ B ∈ F

#check @Frankl.IsUnionClosed

/-! ## Nontriviality -/

/-- The union of all sets in F, i.e., the "ground set" ⋃F. -/
def groundSet {α : Type*} [DecidableEq α] (F : SetFamily α) : Finset α :=
  F.sup id

#check @Frankl.groundSet

/-- A set family is nontrivial if:
    (1) it is nonempty,
    (2) not all sets in F are empty (equivalently, the ground set is nonempty).
    This rules out the degenerate case F = {∅}.
    Note: some formulations require ∅ ∉ F; here we use the weaker condition
    that F is not the singleton {∅}. -/
def IsNontrivial {α : Type*} [DecidableEq α] (F : SetFamily α) : Prop :=
  F.Nonempty ∧ groundSet F ≠ ∅

#check @Frankl.IsNontrivial

/-! ## Element frequency -/

/-- The frequency of element x in family F: the number of sets in F that contain x. -/
def elemFreq {α : Type*} [DecidableEq α] (F : SetFamily α) (x : α) : ℕ :=
  (F.filter (fun S => x ∈ S)).card

#check @Frankl.elemFreq

-- Sanity check: elemFreq counts sets containing x.
example {α : Type*} [DecidableEq α] (F : SetFamily α) (x : α) :
    elemFreq F x = (F.filter (fun S => x ∈ S)).card := rfl

/-! ## Frankl's conjecture -/

/-- **Frankl's Union-Closed Conjecture** (Frankl 1979).
    For every nontrivial union-closed finite set family F,
    there exists an element x in the ground set that appears in
    at least half of the sets in F. -/
theorem FranklConjecture {α : Type*} [DecidableEq α] (F : SetFamily α)
    (hUC : IsUnionClosed F) (hNT : IsNontrivial F) :
    ∃ x ∈ groundSet F, 2 * elemFreq F x ≥ F.card := by
  -- TODO: prove
  sorry

#check @Frankl.FranklConjecture

/-! ## Helper lemmas -/

/-- The good sets (containing x) and bad sets (not containing x) partition F. -/
lemma goodBad_partition {α : Type*} [DecidableEq α] (F : SetFamily α) (x : α) :
    (F.filter (fun S => x ∈ S)).card + (F.filter (fun S => x ∉ S)).card = F.card := by
  have := @Finset.filter_card_add_filter_neg_card_eq_card _ F (fun S => x ∈ S) _
  linarith

#check @Frankl.goodBad_partition

/-- If |F⁺| ≥ |F⁻|, then 2 * |F⁺| ≥ |F|. -/
lemma freq_sufficient {α : Type*} [DecidableEq α] (F : SetFamily α) (x : α)
    (h : (F.filter (fun S => x ∈ S)).card ≥ (F.filter (fun S => x ∉ S)).card) :
    2 * elemFreq F x ≥ F.card := by
  unfold elemFreq
  have hpart := goodBad_partition F x
  omega

#check @Frankl.freq_sufficient

end Frankl
