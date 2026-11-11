/-
FranklProof.Injection
=====================
The injection paradigm for proving Frankl's conjecture.

The key reduction (Milestone M0, proved mathematically):
  To show element x appears in ≥ |F|/2 sets, it suffices to find an
  injective function φ : F⁻ → F⁺ of the form A ↦ A ∪ B(A), where B(A) ∈ F⁺.

  Proof: injectivity gives |F⁺| ≥ |F⁻|, so 2|F⁺| ≥ |F⁺| + |F⁻| = |F|. □

Definitions here:
  - FBad  = F⁻ = sets in F not containing x
  - FGood = F⁺ = sets in F containing x
  - IsInjectionProof: φ is a valid injection witness
  - InjectionSuffices: M0 formalized
  - BSelectionRule: type of a "B-selection" function (a strategy for picking B(A))
-/

import FranklProof.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Card

namespace Frankl

variable {α : Type*} [DecidableEq α]

/-! ## F⁻ and F⁺ decomposition -/

/-- F⁻: the "bad" sets in F — those NOT containing x.
    These are the sets we need to inject into F⁺. -/
def FBad (F : SetFamily α) (x : α) : SetFamily α :=
  F.filter (fun S => x ∉ S)

#check @Frankl.FBad

/-- F⁺: the "good" sets in F — those containing x.
    The image of the injection must land in F⁺. -/
def FGood (F : SetFamily α) (x : α) : SetFamily α :=
  F.filter (fun S => x ∈ S)

#check @Frankl.FGood

-- F⁺ equals the set of sets counted by elemFreq.
lemma FGood_card_eq_elemFreq (F : SetFamily α) (x : α) :
    (FGood F x).card = elemFreq F x := rfl

-- FBad and FGood are both subsets of F.
lemma FBad_subset (F : SetFamily α) (x : α) : FBad F x ⊆ F :=
  Finset.filter_subset _ F

lemma FGood_subset (F : SetFamily α) (x : α) : FGood F x ⊆ F :=
  Finset.filter_subset _ F

-- FBad and FGood partition F.
lemma FBad_FGood_partition (F : SetFamily α) (x : α) :
    (FGood F x).card + (FBad F x).card = F.card := by
  unfold FGood FBad
  have := @Finset.filter_card_add_filter_neg_card_eq_card _ F (fun S => x ∈ S) _
  linarith

#check @Frankl.FBad_FGood_partition

/-! ## Injection witness -/

/-- A function φ : Finset α → Finset α is a valid injection proof for element x
    in family F if:
    1. For every A ∈ F⁻, φ(A) ∈ F⁺  (the image lands in the good sets)
    2. For every A ∈ F⁻, φ(A) = A ∪ B for some B ∈ F⁺  (the form of φ)
    3. φ is injective on F⁻  (the key property giving |F⁺| ≥ |F⁻|)

    Condition 2 is formalized as: A ⊆ φ(A) and x ∈ φ(A).
    (We do not require a single B that works for all A; B may depend on A.) -/
def IsInjectionProof (F : SetFamily α) (x : α) (φ : Finset α → Finset α) : Prop :=
  -- (1) φ maps FBad into FGood
  (∀ A ∈ FBad F x, φ A ∈ FGood F x) ∧
  -- (2) φ(A) has the form A ∪ B for some B ∈ FGood: equivalently A ⊆ φ(A)
  (∀ A ∈ FBad F x, A ⊆ φ A) ∧
  -- (3) φ is injective on FBad
  (∀ A ∈ FBad F x, ∀ A' ∈ FBad F x, φ A = φ A' → A = A')

#check @Frankl.IsInjectionProof

/-- Stricter version of IsInjectionProof where φ(A) = A ∪ B(A) is explicitly
    witnessed by a B-selection function σ : Finset α → Finset α → Finset α
    where σ A F_good picks B ∈ FGood.
    This is the version that BSelectionRule functions instantiate. -/
def IsInjectionProofViaBSelection
    (F : SetFamily α) (x : α)
    (σ : Finset α → SetFamily α → α → Finset α) : Prop :=
  let φ := fun A => A ∪ σ A (FGood F x) x
  IsInjectionProof F x φ

#check @Frankl.IsInjectionProofViaBSelection

/-! ## Milestone M0: injection suffices -/

/-- **InjectionSuffices** (Milestone M0).
    If there exists an injection φ : F⁻ → F⁺ of the form A ↦ A ∪ B(A),
    then element x appears in at least half the sets of F.

    Proof sketch: injectivity of φ|_{F⁻} into F⁺ gives |F⁺| ≥ |F⁻|.
    Since |F⁺| + |F⁻| = |F|, we get 2|F⁺| ≥ |F|. □ -/
theorem InjectionSuffices (F : SetFamily α) (x : α)
    (φ : Finset α → Finset α) (hφ : IsInjectionProof F x φ) :
    2 * elemFreq F x ≥ F.card := by
  -- Unpack the injection proof conditions.
  obtain ⟨himg, _, hinj⟩ := hφ
  -- The injection φ : FBad F x → FGood F x is injective.
  -- Therefore |FGood F x| ≥ |FBad F x|.
  have hcard : (FGood F x).card ≥ (FBad F x).card := by
    -- Finset.card_le_card_of_injOn : (∀ a ∈ s, f a ∈ t) → Set.InjOn f ↑s → s.card ≤ t.card
    apply Finset.card_le_card_of_injOn φ himg
    intro a ha b hb hab
    exact hinj a ha b hb hab
  -- Now use the partition |F⁺| + |F⁻| = |F| to conclude.
  have hpart := FBad_FGood_partition F x
  rw [← FGood_card_eq_elemFreq]
  omega

#check @Frankl.InjectionSuffices

/-! ## B-selection rule type -/

/-- A B-selection rule is a function that, given:
    - A : a "bad" set (A ∈ F⁻, x ∉ A),
    - F_good : the family F⁺ of good sets,
    - x : the distinguished element,
    returns a "B" set to union with A.

    Convention: the rule returns some B ∈ F_good (the caller must verify this).
    If no suitable B exists, the rule may return ∅ or any default. -/
def BSelectionRule (α : Type*) [DecidableEq α] :=
  Finset α → SetFamily α → α → Finset α

#check @Frankl.BSelectionRule

/-- Applying a B-selection rule σ to build the injection map φ(A) = A ∪ σ(A, F⁺, x). -/
def applyBRule (σ : BSelectionRule α) (F : SetFamily α) (x : α) :
    Finset α → Finset α :=
  fun A => A ∪ σ A (FGood F x) x

#check @Frankl.applyBRule

/-- A BSelectionRule σ is a valid injection proof for (F, x) if
    applyBRule σ F x satisfies IsInjectionProof. -/
def BRuleIsValid (σ : BSelectionRule α) (F : SetFamily α) (x : α) : Prop :=
  IsInjectionProof F x (applyBRule σ F x)

#check @Frankl.BRuleIsValid

end Frankl
