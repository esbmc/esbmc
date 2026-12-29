import Goto.Semantics

/-! Weakest precondition. It recurses on a step budget rather than on
`P.length - pc`, so that `simp` can unfold it on a concrete program. -/
namespace Goto

/-- One instruction, given the precondition `rec` of its successors. A backward
jump must never be taken until loops are supported. -/
def wpInstr (rec : Nat → State → Prop) (pc : Nat) (σ : State) :
    Option Instr → Prop
  | none => True
  | some .halt => True
  | some .skip => rec (pc + 1) σ
  | some (.assign (t := t) x e) => rec (pc + 1) (σ.set t x (e.eval σ))
  | some (.havoc t x) => ∀ v, rec (pc + 1) (σ.set t x v)
  | some (.assume g) => g.eval σ = true → rec (pc + 1) σ
  | some (.assert g) => g.eval σ = true ∧ rec (pc + 1) σ
  | some (.goto g k) =>
    (g.eval σ = true → pc < k ∧ rec k σ) ∧
    (g.eval σ = false → rec (pc + 1) σ)

def wpFuel (P : Program) : Nat → Nat → State → Prop
  | 0, _, _ => True
  | n + 1, pc, σ => wpInstr (wpFuel P n) pc σ P[pc]?

def wp (P : Program) (pc : Nat) (σ : State) : Prop :=
  wpFuel P P.length pc σ

theorem wpInstr_congr {rec rec' : Nat → State → Prop} {pc : Nat}
    (h : ∀ k σ, pc < k → rec k σ = rec' k σ) (σ : State) (i : Option Instr) :
    wpInstr rec pc σ i = wpInstr rec' pc σ i := by
  match i with
  | none | some .halt => rfl
  | some .skip | some (.assign _ _) | some (.havoc _ _)
  | some (.assume _) | some (.assert _) => simp [wpInstr, h]
  | some (.goto g k) =>
    have : (pc < k ∧ rec k σ) = (pc < k ∧ rec' k σ) :=
      propext (and_congr_right fun hk => by rw [h k σ hk])
    simp [wpInstr, h, this]

theorem wpFuel_of_length_le {P : Program} {pc : Nat} (h : P.length ≤ pc)
    (n : Nat) (σ : State) : wpFuel P n pc σ = True := by
  cases n <;> simp [wpFuel, wpInstr, List.getElem?_eq_none h]

theorem wpFuel_irrel (P : Program) (n m pc : Nat) (σ : State)
    (hn : P.length - pc ≤ n) (hm : P.length - pc ≤ m) :
    wpFuel P n pc σ = wpFuel P m pc σ := by
  induction n generalizing m pc σ with
  | zero =>
    have h : P.length ≤ pc := by omega
    rw [wpFuel_of_length_le h, wpFuel_of_length_le h]
  | succ n ih =>
    cases m with
    | zero =>
      have h : P.length ≤ pc := by omega
      rw [wpFuel_of_length_le h, wpFuel_of_length_le h]
    | succ m =>
      exact wpInstr_congr
        (fun k σ hk => ih m k σ (by omega) (by omega)) σ P[pc]?

theorem wp_eq (P : Program) (pc : Nat) (σ : State) :
    wp P pc σ = wpInstr (wp P) pc σ P[pc]? :=
  wpFuel_irrel P P.length (P.length + 1) pc σ (by omega) (by omega)

def Forward (P : Program) : Prop :=
  ∀ (pc : Nat) (g : Expr .bool) (k : Nat),
    P[pc]? = some (Instr.goto g k) → pc < k

end Goto
