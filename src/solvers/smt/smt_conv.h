#ifndef _ESBMC_PROP_SMT_SMT_CONV_H_
#define _ESBMC_PROP_SMT_SMT_CONV_H_

#include <memory>
#include <string>
#include <unordered_set>
#include <irep2/irep2.h>
#include <util/base/threeval.h>
#include <solvers/smt/smt_result.h>

// Forward declaration only: the full solver implementation lives in
// smt_solver.h and is deliberately NOT pulled in here, so that including
// smt_conv.h does not expose smt_astt / smt_sortt / ast_vec or the AST/sort
// construction machinery to the rest of ESBMC.
class smt_solver_baset;

/** Slim, frontend-facing SMT interface.
 *
 *  smt_convt owns a full solver implementation (smt_solver_baset) and exposes
 *  only the expr2tc-level API that the rest of ESBMC needs: convert an SSA
 *  equation, solve, and read back model values. The solver-handle types
 *  (smt_astt, smt_sortt, ast_vec) and the AST/sort construction machinery stay
 *  inside smt_solver_baset and are not reachable through this header.
 *
 *  Callers that genuinely need the implementation (the equation conversion
 *  loop, runtime_encoded_equationt) reach it through solver(); this is a
 *  transitional escape hatch while the conversion loop still lives in
 *  goto-symex. */
class smt_convt
{
public:
  explicit smt_convt(std::unique_ptr<smt_solver_baset> impl);
  ~smt_convt();

  // --- Minimal external API, forwarded to the implementation ---

  void push_ctx();
  void pop_ctx();
  smt_resultt dec_solve();
  /** dec_solve within @p ms milliseconds, where the solver can limit it. */
  smt_resultt dec_solve_within(unsigned ms);
  /** Solve with each boolean expression in @p assumptions held true for this
   *  query only. */
  smt_resultt dec_solve_assuming(const std::vector<expr2tc> &assumptions);
  /** The assumptions of the last UNSAT dec_solve_assuming that the proof
   *  needed. Needs the smt-unsat-assumptions option. */
  std::vector<expr2tc> unsat_assumptions();
  bool supports_assumptions() const;
  void pre_solve();
  void close_int_to_ptr();
  const std::string solver_text();

  /** Encode an expression into the solver context. The resulting solver AST
   *  is retained internally (the SSA equation only needs the side effect of
   *  conversion, never the handle), so neither these nor any other smt_convt
   *  method exposes a solver-handle type. */
  void convert_ast(const expr2tc &expr);
  void convert_laid_out_lazily(const expr2tc &expr);
  void convert_assign(const expr2tc &expr);
  /** Like convert_assign, but only binds the symbol to its value; nothing is
   *  asserted. */
  void define(const expr2tc &expr);

  /** Re-register the address-space entry for a renumbered dynamic object. */
  void renumber_symbol_address(
    const expr2tc &guard,
    const expr2tc &addr_symbol,
    const expr2tc &new_size);

  /** Fetch the model value of an expression. */
  expr2tc get(const expr2tc &expr);
  expr2tc get_by_type(const expr2tc &expr);
  expr2tc get_by_ast(const expr2tc &expr);

  /** Boolean model value of an expression. */
  tvt l_get(const expr2tc &expr);

  /** Whether a satisfiable result can be turned into a model. False for the
   *  subprocess SMT-LIB backends with no interactive model solver attached:
   *  they answer sat/unsat, but get() and l_get() have nothing to read. */
  bool has_model() const;

  /** Whether the formula has uninterpreted functions in place of nonlinear
   *  operations, so that only its unsatisfiability is conclusive. */
  bool abstracted_nonlinear() const;

  /** Assert a boolean expression into the solver context. */
  void assert_expr(const expr2tc &e);
  /** Record divisions in @p expr so the modulus conversion can lower a
   *  remainder compositionally exactly when its operands are also
   *  divided somewhere in the formula. Nodes in @p seen are skipped and
   *  visited ones added, so a set shared across calls walks each node
   *  once; the expressions must outlive @p seen. */
  void note_division_operands(
    const expr2tc &expr,
    std::unordered_set<const expr2t *> &seen);
  /** Bracket the conversion of one SSA step by its guard and condition, and
   *  name the assignment it makes, if any. Every step must be bracketed; a
   *  bitcast converted outside one is read by no rebuild. */
  void begin_step(const expr2tc &guard, const expr2tc &cond);
  void note_assignment(const expr2tc &lhs, const expr2tc &rhs);
  /** Report the formula's assignments, in order, before converting them, so
   *  that a pointer compares by address only where it may be offset from one
   *  made from an integer (#11477). */
  void track_pointer_provenance();
  void note_pointer_provenance(const expr2tc &lhs, const expr2tc &rhs);
  void end_step();

  /** Convert and dump an expression in SMT format (--ssa-smt-trace). */
  void dump_expr(const expr2tc &expr);
  std::string dump_smt();
  void print_model();

private:
  /** Run @p solve until it is UNSAT or its model needs no deferred layout. */
  template <class Solve>
  smt_resultt solve_laying_out(Solve solve);

  std::unique_ptr<smt_solver_baset> solver_impl;
  std::vector<expr2tc> last_assumptions;
};

/** The distance between consecutive elements of type @p row in a flattened
 *  array: 1 for a scalar, the product of the padded extents for an array. */
expr2tc row_stride(const type2tc &row);

#endif /* _ESBMC_PROP_SMT_SMT_CONV_H_ */
