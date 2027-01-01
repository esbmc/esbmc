#ifndef SOLVERS_SMT_SMT_AST_H_
#define SOLVERS_SMT_SMT_AST_H_

#include <solvers/smt/smt_sort.h>

#include <irep2/irep2_expr.h>
#include <util/message/message.h>

class smt_solver_baset;

/** Storage of an SMT function application.
 *  This class represents a single SMT function app, abstractly. Solver
 *  converter classes must extend this and add whatever fields are necessary
 *  to represent a function application in the solver they support. A converted
 *  expression becomes an SMT function application; that is then handed around
 *  the rest of the SMT conversion code as an smt_ast.
 *
 *  While an expression becomes an smt_ast, the inverse is not true, and a
 *  single expression may in fact become many smt_asts in various places. See
 *  smt_solver_baset for more details on how conversion occurs.
 *
 *  The function arguments and the actual function application itself are all
 *  abstract and dealt with by the solver converter class. Only the sort needs
 *  to be available for us to make conversion decisions.
 *  @see smt_solver_baset
 *  @see smt_sort
 */

class smt_ast;
typedef const smt_ast *smt_astt;

class smt_ast
{
public:
  /** The sort of this function application. */
  smt_sortt sort;

  /** The solver context */
  const smt_solver_baset *context;

  smt_ast(smt_solver_baset *ctx, smt_sortt s);
  virtual ~smt_ast() = default;

  /** The same solver term under a different sort. The default rewrites this
   *  node's sort in place, which is what the bit-vector-only backends have
   *  always relied on -- there both sorts are the same solver sort. A backend
   *  where they are genuinely different solver sorts must return a fresh node,
   *  or the rewrite corrupts every other holder of this shared ast. */
  virtual smt_astt with_sort(smt_solver_baset *ctx, smt_sortt s) const;

  // "this" is the true operand.
  virtual smt_astt
  ite(smt_solver_baset *ctx, smt_astt cond, smt_astt falseop) const;

  /** Abstractly produce an equality. Does the right thing (TM) whether it's
   *  a normal piece of AST or a tuple / array.
   *  @param ctx SMT context to produce the equality in.
   *  @param other Piece of AST to compare 'this' with.
   *  @return Boolean typed AST representing an equality */
  virtual smt_astt eq(smt_solver_baset *ctx, smt_astt other) const;

  /** Abstractly produce an assign. Defaults to being an equality, however
   *  for some special cases up to the backend, there may be optimizations made
   *  for array or tuple assigns, and so forth.
   *  @param ctx SMT context to do the assignment in.
   *  @param sym Symbol to assign to */
  virtual void assign(smt_solver_baset *ctx, smt_astt sym) const;

  /** Abstractly produce an "update", i.e., an array 'with' or tuple 'with'.
   *  @param ctx SMT context to make this update in.
   *  @param value Value to insert into the updated field
   *  @param idx Array index or tuple field
   *  @param idx_expr If an array, expression representing the index
   *  @return AST of this type, representing the update */
  virtual smt_astt update(
    smt_solver_baset *ctx,
    smt_astt value,
    unsigned int idx,
    const expr2tc &idx_expr = expr2tc()) const;

  /** Select a value from an array, for both normal arrays and tuple arrays.
   *  @param ctx SMT context to produce this in.
   *  @param idx Index to select the value from.
   *  @return AST of the array's range sort representing the selected item */
  virtual smt_astt select(smt_solver_baset *ctx, const expr2tc &idx) const;

  /** Project a member from a structure, or an field-array from a struct array.
   *  @param ctx SMT context to produce this in.
   *  @param elem Struct index to project.
   *  @return AST representing the chosen element / element-array */
  virtual smt_astt project(smt_solver_baset *ctx, unsigned int elem) const;

  /** The term holding the element of this array at constant @p index, for
   * reading the model: adds no constraint. Null where the model leaves it free.
   */
  virtual smt_astt
  element_in_model(smt_solver_baset *ctx, const expr2tc &index) const;

  /** Whether this array is only constrained at the indices recorded for it. */
  virtual bool constrained_at_recorded_indexes() const
  {
    return false;
  }

  virtual void dump() const
  {
    log_status("Chosen solver doesn't support printing the AST\n");
  }
};

template <typename solver_ast>
class solver_smt_ast : public smt_ast
{
public:
  solver_smt_ast(smt_solver_baset *ctx, solver_ast _a, smt_sortt s)
    : smt_ast(ctx, s), a(_a)
  {
  }

  typedef solver_ast solver_ast_type;
  solver_ast_type a;
};

#ifdef NDEBUG
#  define dynamic_cast static_cast
#endif
template <typename derived_class>
const derived_class *to_solver_smt_ast(smt_astt s)
{
  const derived_class *r = dynamic_cast<const derived_class *>(s);
  assert(r);
  return r;
}
#ifdef dynamic_cast
#  undef dynamic_cast
#endif

#endif /* SOLVERS_SMT_SMT_AST_H_ */
