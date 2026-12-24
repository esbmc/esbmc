/-! GOTO programs: the fragment of bools and bit-vectors with forward and
backward jumps. Expressions are typed, so evaluation is total. -/
namespace Goto

inductive Ty where
  | bool
  | bv (w : Nat)
  deriving DecidableEq

abbrev Ty.Val : Ty → Type
  | .bool => Bool
  | .bv w => BitVec w

/-- `sdiv` and `srem` apply unless both C operands are unsigned. Operands have
one width: a printer must cast a shift count as `shift_count` does
(`irep2_utils.cpp`), which saturates a wider count rather than truncating it. -/
inductive BinOp where
  | add | sub | mul | udiv | sdiv | urem | srem
  | and | or | xor | shl | lshr | ashr

inductive CmpOp where
  | eq | ne | ult | ule | slt | sle

/-- ESBMC's `overflow-` predicates. -/
inductive OvfOp where
  | uadd | sadd | usub | ssub | umul | smul | sdiv

inductive Expr : Ty → Type where
  | var {t} (x : Nat) : Expr t
  | lit {w} (v : BitVec w) : Expr (.bv w)
  | blit (b : Bool) : Expr .bool
  | bin {w} (op : BinOp) (a b : Expr (.bv w)) : Expr (.bv w)
  | neg {w} (a : Expr (.bv w)) : Expr (.bv w)
  | bitnot {w} (a : Expr (.bv w)) : Expr (.bv w)
  | cmp {w} (op : CmpOp) (a b : Expr (.bv w)) : Expr .bool
  | ovf {w} (op : OvfOp) (a b : Expr (.bv w)) : Expr .bool
  | negOvfS {w} (a : Expr (.bv w)) : Expr .bool
  | not (a : Expr .bool) : Expr .bool
  | and (a b : Expr .bool) : Expr .bool
  | or (a b : Expr .bool) : Expr .bool
  | implies (a b : Expr .bool) : Expr .bool
  | ite {t} (c : Expr .bool) (a b : Expr t) : Expr t
  | zext {w} (v : Nat) (a : Expr (.bv w)) : Expr (.bv v)
  | sext {w} (v : Nat) (a : Expr (.bv w)) : Expr (.bv v)
  | ofBool {w} (a : Expr .bool) : Expr (.bv w)

inductive Instr where
  /-- `SKIP`, `LOCATION` and `DEAD`. -/
  | skip
  | assign {t} (x : Nat) (e : Expr t)
  /-- `DECL` and assignment of a nondeterministic value. -/
  | havoc (t : Ty) (x : Nat)
  | assume (g : Expr .bool)
  | assert (g : Expr .bool)
  /-- `IF g THEN GOTO target`, where `target` indexes the program. -/
  | goto (g : Expr .bool) (target : Nat)
  /-- `RETURN` and `END_FUNCTION` of the entry function. -/
  | halt

abbrev Program := List Instr

end Goto
