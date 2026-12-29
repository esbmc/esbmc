import Goto.Interp
import Goto.Soundness

/-! The build fails if a main theorem starts to depend on `sorry` or on an
axiom outside Lean's own. -/

/-- info: 'Goto.safe_of_wp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Goto.safe_of_wp

/-- info: 'Goto.safe_iff_wp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Goto.safe_iff_wp

/-- info: 'Goto.not_safeFrom_iff_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Goto.not_safeFrom_iff_run
