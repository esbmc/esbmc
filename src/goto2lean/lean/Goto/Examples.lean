import Goto.Soundness
import Std.Tactic.BVDecide

/-! `wp` must unfold to goals `bv_decide` can decide. -/
namespace Goto.Examples

abbrev u32 := Ty.bv 32
abbrev x (i : Nat) : Expr u32 := .var i

/-- `m = lo + (hi - lo) / 2`, assuming `lo <= hi`. -/
def midpoint : Program :=
  [ .havoc u32 0, .havoc u32 1,
    .assume (.cmp .ule (x 0) (x 1)),
    .assign 2 (.bin .add (x 0) (.bin .udiv (.bin .sub (x 1) (x 0)) (.lit 2))),
    .assert (.and (.cmp .ule (x 0) (x 2)) (.cmp .ule (x 2) (x 1))),
    .halt ]

theorem midpoint_safe : Safe midpoint := by
  apply safe_of_wp
  intro σ
  simp [midpoint, wp, wpFuel, wpInstr, Expr.eval, State.set, BinOp.eval, CmpOp.eval, Ty.Val, u32]
  bv_decide

/-- `if (a < b) m = b; else m = a; assert(m >= a && m >= b);` -/
def max : Program :=
  [ .havoc u32 0, .havoc u32 1,
    .goto (.not (.cmp .ult (x 0) (x 1))) 5,
    .assign 2 (x 1),
    .goto (.blit true) 6,
    .assign 2 (x 0),
    .assert (.and (.cmp .ule (x 0) (x 2)) (.cmp .ule (x 1) (x 2))),
    .halt ]

theorem max_safe : Safe max := by
  apply safe_of_wp
  intro σ
  simp [max, wp, wpFuel, wpInstr, Expr.eval, State.set, CmpOp.eval, Ty.Val, u32]
  intro a b
  constructor <;> intro _ <;> bv_decide

/-- `(lo + hi) / 2` wraps around. -/
def midpointWraps : Program :=
  [ .assign 2 (.bin .udiv (.bin .add (x 0) (x 1)) (.lit 2)),
    .assert (.cmp .ule (x 0) (x 2)),
    .halt ]

theorem midpointWraps_unsafe : ¬ Safe midpointWraps := by
  intro h
  let σ : State := State.set (fun
    | .bool, _ => false
    | .bv _, _ => 0) u32 0 0x80000000#32
  have forward : Forward midpointWraps := by
    intro pc g k hi
    have : ∀ i ∈ midpointWraps, i ≠ .goto g k := by simp [midpointWraps]
    exact absurd rfl (this _ (List.mem_of_getElem? hi))
  have := (safe_iff_wp forward).mp h (State.set σ u32 1 0x80000000#32)
  simp [σ, midpointWraps, wp, wpFuel, wpInstr, Expr.eval, State.set, BinOp.eval, CmpOp.eval, Ty.Val, u32] at this

end Goto.Examples
