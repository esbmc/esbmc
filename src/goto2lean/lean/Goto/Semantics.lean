import Goto.Syntax

/-! Small-step semantics. This file and `Goto.Syntax` are the specification:
the theorems elsewhere say nothing about a behaviour that is wrong here.
It models ESBMC's bit-vector encoding, not `--ir`. `Safe` is partial
correctness: it ignores termination and unwinding assertions. -/
namespace Goto

/-- Every variable holds a value from the start, chosen arbitrarily. -/
abbrev State := (t : Ty) → Nat → t.Val

def State.set (σ : State) (t : Ty) (x : Nat) (v : t.Val) : State :=
  fun t' y => if h : t = t' then (if x = y then h ▸ v else σ t' y) else σ t' y

/-- A zero divisor follows SMT-LIB, as in ESBMC's encoding; ESBMC reports it
through a separate `ASSERT`. A shift by the width or more shifts every bit out. -/
def BinOp.eval {w} : BinOp → BitVec w → BitVec w → BitVec w
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .udiv, a, b => a.smtUDiv b
  | .sdiv, a, b => a.smtSDiv b
  | .urem, a, b => a % b
  | .srem, a, b => a.srem b
  | .and, a, b => a &&& b
  | .or, a, b => a ||| b
  | .xor, a, b => a ^^^ b
  | .shl, a, b => a <<< b
  | .lshr, a, b => a >>> b
  | .ashr, a, b => a.sshiftRight' b

/-- Compiled Lean cannot shift by a huge count, so run shifts with the count
capped at the width, which gives the same value. -/
def BinOp.evalCapped {w} (op : BinOp) (a b : BitVec w) : BitVec w :=
  match op with
  | .shl => a <<< min b.toNat w
  | .lshr => a >>> min b.toNat w
  | .ashr => a.sshiftRight (min b.toNat w)
  | op => op.eval a b

@[csimp] theorem BinOp.eval_eq_evalCapped : @BinOp.eval = @BinOp.evalCapped := by
  funext w op a b
  have cap : b.toNat < w ∧ min b.toNat w = b.toNat ∨
      w ≤ b.toNat ∧ min b.toNat w = w := by omega
  cases op <;> try rfl
  all_goals
    rcases cap with ⟨_, e⟩ | ⟨h, e⟩ <;>
      simp only [BinOp.eval, BinOp.evalCapped, e, BitVec.shiftLeft_eq',
        BitVec.ushiftRight_eq', BitVec.sshiftRight_eq']
  · rw [BitVec.shiftLeft_eq_zero h, BitVec.shiftLeft_eq_zero (Nat.le_refl w)]
  · rw [BitVec.ushiftRight_eq_zero h,
      BitVec.ushiftRight_eq_zero (Nat.le_refl w)]
  · ext i hi
    simp only [BitVec.getElem_sshiftRight]
    rw [dite_eq_right (by omega), dite_eq_right (by omega)]

def CmpOp.eval {w} : CmpOp → BitVec w → BitVec w → Bool
  | .eq, a, b => a == b
  | .ne, a, b => a != b
  | .ult, a, b => a.ult b
  | .ule, a, b => a.ule b
  | .slt, a, b => a.slt b
  | .sle, a, b => a.sle b

def OvfOp.eval {w} : OvfOp → BitVec w → BitVec w → Bool
  | .uadd, a, b => a.uaddOverflow b
  | .sadd, a, b => a.saddOverflow b
  | .usub, a, b => a.usubOverflow b
  | .ssub, a, b => a.ssubOverflow b
  | .umul, a, b => a.umulOverflow b
  | .smul, a, b => a.smulOverflow b
  | .sdiv, a, b => a.sdivOverflow b

def Expr.eval (σ : State) : {t : Ty} → Expr t → t.Val
  | t, .var x => σ t x
  | _, .lit v => v
  | _, .blit b => b
  | _, .bin op a b => op.eval (a.eval σ) (b.eval σ)
  | _, .neg a => -(a.eval σ)
  | _, .bitnot a => ~~~(a.eval σ)
  | _, .cmp op a b => op.eval (a.eval σ) (b.eval σ)
  | _, .ovf op a b => op.eval (a.eval σ) (b.eval σ)
  | _, .negOvfS (w := w) a => a.eval σ == BitVec.intMin w
  | _, .not a => !(a.eval σ)
  | _, .and a b => a.eval σ && b.eval σ
  | _, .or a b => a.eval σ || b.eval σ
  | _, .implies a b => !(a.eval σ) || b.eval σ
  | _, .ite c a b => bif c.eval σ then a.eval σ else b.eval σ
  | _, .zext v a => (a.eval σ).setWidth v
  | _, .sext v a => (a.eval σ).signExtend v
  | _, .ofBool (w := w) a => (BitVec.ofBool (a.eval σ)).setWidth w

structure Config where
  pc : Nat
  σ : State

/-- A false `ASSUME` or `ASSERT` has no successor. -/
inductive Step (P : Program) : Config → Config → Prop where
  | skip {pc σ} : P[pc]? = some .skip → Step P ⟨pc, σ⟩ ⟨pc + 1, σ⟩
  | assign {pc σ t x} {e : Expr t} : P[pc]? = some (.assign x e) →
      Step P ⟨pc, σ⟩ ⟨pc + 1, σ.set t x (e.eval σ)⟩
  | havoc {pc σ t x} (v : t.Val) : P[pc]? = some (.havoc t x) →
      Step P ⟨pc, σ⟩ ⟨pc + 1, σ.set t x v⟩
  | assume {pc σ g} : P[pc]? = some (.assume g) → g.eval σ = true →
      Step P ⟨pc, σ⟩ ⟨pc + 1, σ⟩
  | assert {pc σ g} : P[pc]? = some (.assert g) → g.eval σ = true →
      Step P ⟨pc, σ⟩ ⟨pc + 1, σ⟩
  | jump {pc σ g k} : P[pc]? = some (.goto g k) → g.eval σ = true →
      Step P ⟨pc, σ⟩ ⟨k, σ⟩
  | fall {pc σ g k} : P[pc]? = some (.goto g k) → g.eval σ = false →
      Step P ⟨pc, σ⟩ ⟨pc + 1, σ⟩

inductive Reach (P : Program) (c : Config) : Config → Prop where
  | refl : Reach P c c
  | tail {d e} : Reach P c d → Step P d e → Reach P c e

def Fails (P : Program) (c : Config) : Prop :=
  ∃ g, P[c.pc]? = some (.assert g) ∧ g.eval c.σ = false

def SafeFrom (P : Program) (c : Config) : Prop :=
  ∀ d, Reach P c d → ¬ Fails P d

/-- No execution from any initial state fails an assertion. -/
def Safe (P : Program) : Prop := ∀ σ, SafeFrom P ⟨0, σ⟩

end Goto
