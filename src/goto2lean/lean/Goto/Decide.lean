import Goto.Soundness
import Std.Tactic.BVDecide

/-! The tactic that `--goto2lean-program` ends its output with. -/
namespace Goto

/-- Proves `Safe P` for a loop-free `P`: unfolds `wp P` and leaves each path's
assertions to `bv_decide`. -/
macro "goto_decide" P:ident : tactic => `(tactic| (
  apply safe_of_wp
  intro σ
  simp [$P:ident, wp, wpFuel, wpInstr, Expr.eval, State.set, BinOp.eval,
    CmpOp.eval, OvfOp.eval, Ty.Val]
  all_goals repeat' (first | apply And.intro | intro)
  all_goals bv_decide))

end Goto
