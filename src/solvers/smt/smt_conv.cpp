#include <solvers/smt/smt_conv.h>
#include <solvers/smt/smt_solver.h>

smt_convt::smt_convt(std::unique_ptr<smt_solver_baset> impl)
  : solver_impl(std::move(impl))
{
}

smt_convt::~smt_convt() = default;

void smt_convt::push_ctx()
{
  solver_impl->push_ctx();
}

void smt_convt::pop_ctx()
{
  solver_impl->pop_ctx();
}

template <class Solve>
smt_resultt smt_convt::solve_laying_out(Solve solve)
{
  smt_resultt res;
  do
    res = solve();
  while (res == P_SATISFIABLE && solver_impl->assert_overlapping_layouts());
  return res;
}

smt_resultt smt_convt::dec_solve()
{
  return solve_laying_out([this] { return solver_impl->dec_solve(); });
}

smt_resultt smt_convt::dec_solve_within(unsigned ms)
{
  return solve_laying_out([&] { return solver_impl->dec_solve_within(ms); });
}

smt_resultt
smt_convt::dec_solve_assuming(const std::vector<expr2tc> &assumptions)
{
  last_assumptions = assumptions;
  smt_solver_baset::ast_vec asts;
  for (const expr2tc &a : assumptions)
    asts.push_back(solver_impl->convert_ast(a));
  return solve_laying_out(
    [&] { return solver_impl->dec_solve_assuming(asts); });
}

std::vector<expr2tc> smt_convt::unsat_assumptions()
{
  std::vector<expr2tc> core;
  for (const expr2tc &a : last_assumptions)
    if (solver_impl->is_unsat_assumption(solver_impl->convert_ast(a)))
      core.push_back(a);
  return core;
}

void smt_convt::define(const expr2tc &expr)
{
  solver_impl->define(expr);
}

bool smt_convt::supports_assumptions() const
{
  return solver_impl->supports_assumptions();
}

void smt_convt::close_int_to_ptr()
{
  solver_impl->close_int_to_ptr();
}

void smt_convt::pre_solve()
{
  solver_impl->pre_solve();
}

const std::string smt_convt::solver_text()
{
  return solver_impl->solver_text();
}

expr2tc smt_convt::get(const expr2tc &expr)
{
  return solver_impl->get(expr);
}

expr2tc smt_convt::get_by_type(const expr2tc &expr)
{
  return solver_impl->get_by_type(expr);
}

expr2tc smt_convt::get_by_ast(const expr2tc &expr)
{
  return solver_impl->get_by_ast(expr);
}

tvt smt_convt::l_get(const expr2tc &expr)
{
  return solver_impl->l_get(expr);
}

bool smt_convt::has_model() const
{
  return solver_impl->has_model();
}

bool smt_convt::abstracted_nonlinear() const
{
  return solver_impl->abstracted_nonlinear;
}

void smt_convt::assert_expr(const expr2tc &e)
{
  solver_impl->assert_expr(e);
}

void smt_convt::note_division_operands(
  const expr2tc &expr,
  std::unordered_set<const expr2t *> &seen)
{
  solver_impl->note_division_operands(expr, seen);
}

void smt_convt::track_pointer_provenance()
{
  solver_impl->track_pointer_provenance();
}

void smt_convt::note_pointer_provenance(const expr2tc &lhs, const expr2tc &rhs)
{
  solver_impl->note_pointer_provenance(lhs, rhs);
}

void smt_convt::begin_step(const expr2tc &guard, const expr2tc &cond)
{
  solver_impl->begin_step(guard, cond);
}

void smt_convt::note_assignment(const expr2tc &lhs, const expr2tc &rhs)
{
  solver_impl->note_assignment(lhs, rhs);
}

void smt_convt::end_step()
{
  solver_impl->end_step();
}

void smt_convt::convert_ast(const expr2tc &expr)
{
  // Discard the handle: callers only need the expression encoded into the
  // solver, and the AST is retained in the implementation's cache.
  solver_impl->convert_ast(expr);
}

void smt_convt::convert_laid_out_lazily(const expr2tc &expr)
{
  solver_impl->convert_laid_out_lazily(expr);
}

void smt_convt::convert_assign(const expr2tc &expr)
{
  solver_impl->convert_assign(expr);
}

void smt_convt::renumber_symbol_address(
  const expr2tc &guard,
  const expr2tc &addr_symbol,
  const expr2tc &new_size)
{
  solver_impl->renumber_symbol_address(guard, addr_symbol, new_size);
}

void smt_convt::dump_expr(const expr2tc &expr)
{
  solver_impl->dump_expr(expr);
}

std::string smt_convt::dump_smt()
{
  return solver_impl->dump_smt();
}

void smt_convt::print_model()
{
  solver_impl->print_model();
}
