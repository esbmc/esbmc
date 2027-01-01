#ifndef CPROVER_BASIC_SYMEX_EQUATION_H
#define CPROVER_BASIC_SYMEX_EQUATION_H

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <goto-programs/goto_program.h>
#include <goto-symex/equation/symex_target.h>
#include <list>
#include <map>
#include <memory>
#include <util/config/config.h>
#include <irep2/irep2.h>
#include <util/symtab/namespace.h>
#include <util/base/threeval.h>
#include <vector>

class goto_functionst;
class smt_convt;

/// Whether an object of @p type can hold a pointer. Conservative on an
/// unresolved tag.
bool holds_pointer(const type2tc &type);

class symex_target_equationt : public symex_targett
{
public:
  class SSA_stept;

  symex_target_equationt(const namespacet &_ns) : ns(_ns), output_count(0)
  {
    debug_print = config.options.get_bool_option("symex-ssa-trace");
    ssa_trace = config.options.get_bool_option("ssa-trace");
    ssa_smt_trace = config.options.get_bool_option("ssa-smt-trace");
  }

  // assignment to a variable - lhs must be a symbol
  void assignment(
    const expr2tc &guard,
    const expr2tc &lhs,
    const expr2tc &original_lhs,
    const expr2tc &rhs,
    const expr2tc &original_rhs,
    const sourcet &source,
    std::vector<stack_framet> stack_trace,
    const bool hidden,
    unsigned loop_number,
    const expr2tc &havoc_entry) override;

  // output
  void output(
    const expr2tc &guard,
    const sourcet &source,
    const std::string &fmt,
    const std::list<expr2tc> &args) override;

  void branching(
    const expr2tc &guard,
    const expr2tc &cond,
    const sourcet &source,
    const bool hidden,
    unsigned loop_number) override;

  // record an assumption
  void assumption(
    const expr2tc &guard,
    const expr2tc &cond,
    const sourcet &source,
    unsigned loop_number) override;

  // record an assertion
  void assertion(
    const expr2tc &guard,
    const expr2tc &cond,
    const expr2tc &cond_neg,
    const std::string &msg,
    std::vector<stack_framet> stack_trace,
    const sourcet &source,
    unsigned loop_number,
    const irep_idt &instance,
    const expr2tc &pointer) override;

  void renumber(
    const expr2tc &guard,
    const expr2tc &symbol,
    const expr2tc &size,
    const sourcet &source) override;

  void event(
    const expr2tc &guard,
    step_typet type,
    const expr2tc &symbol,
    const sourcet &source,
    const expr2tc &old = expr2tc(),
    const expr2tc &footprint = expr2tc(),
    const expr2tc &touches = expr2tc(),
    bool atomic = false) override;

  // `runtime_encoded_equationt` overrides `convert` and supports only the
  // default mode; incremental BMC callers must run probes through the
  // non-incremental path.
  /// How an assertion is encoded.
  ///   Violated       -- `not(assumpt -> cond)`: can the claim be violated?
  ///   PathReachable  -- `assumpt`: is the path to it feasible at all?
  ///   Satisfiable    -- `not(assumpt -> cond_neg)`: can the violation be
  ///                     avoided? UNSAT means every feasible execution
  ///                     violates the claim, so a violation found against an
  ///                     over-approximation is one the approximation's own
  ///                     constraints force (issues #7585, #10642).
  enum class assertion_modet
  {
    Violated,
    PathReachable,
    Satisfiable
  };

  virtual void convert(
    smt_convt &smt_conv,
    assertion_modet mode = assertion_modet::Violated);

  class SSA_stept
  {
  public:
    sourcet source;
    symex_targett::step_typet type;
    /// An assertion's goto_symex_statet::instance_key(), under --check-vacuity;
    /// empty for a claim symex kept on a path an assumption made dead.
    irep_idt instance;

    bool is_assert() const
    {
      return type == symex_targett::ASSERT;
    }
    bool is_assume() const
    {
      return type == symex_targett::ASSUME;
    }
    bool is_assignment() const
    {
      return type == symex_targett::ASSIGNMENT;
    }
    bool is_output() const
    {
      return type == symex_targett::OUTPUT;
    }
    bool is_renumber() const
    {
      return type == symex_targett::RENUMBER;
    }
    bool is_skip() const
    {
      return type == symex_targett::SKIP;
    }
    bool is_branching() const
    {
      return type == symex_targett::BREANCHING;
    }
    bool is_event() const
    {
      return type >= symex_targett::SHARED_READ && type <= symex_targett::HALT;
    }
    bool adds_no_constraint() const
    {
      return is_skip() || is_event();
    }

    expr2tc guard;

    // for ASSIGNMENT; RENUMBER reuses lhs = symbol, rhs = new size, and a
    // --partial-order event lhs = symbol, rhs = old value, original_lhs =
    // footprint and original_rhs = when it touches the object
    expr2tc lhs, rhs;
    expr2tc original_lhs, original_rhs;

    // cond: assume/assert condition, assignment equality, branch guard, or
    // a --partial-order event's clock.
    // comment interned: assertion messages are a small, highly repetitive
    // set ("dereference failure", "array bounds violated", ...), so
    // irep_idt both shrinks the inline footprint (4 bytes vs a 32-byte
    // std::string) and dedups the payload across the many steps that share
    // a message.
    expr2tc cond;
    /// `cond` negated under the execution guard only (issue #10642).
    expr2tc cond_neg;
    irep_idt comment;
    /// The source-level pointer a dereference check is about, else nil.
    expr2tc pointer;

    // OUTPUT-step payload. OUTPUT steps are rare (only printf-family
    // side effects produce them), so the format string and argument
    // lists live in a lazily-allocated side struct rather than inline
    // on every SSA step. This keeps sizeof(SSA_stept) ~80 bytes smaller
    // on the assignment/assume/assert steps that dominate large
    // equations. Access through the output_* helpers below.
    struct output_datat
    {
      std::string format_string;
      std::list<expr2tc> output_args;
      std::list<expr2tc> converted_output_args; // filled during conversion
    };
    std::unique_ptr<output_datat> output_data;

    // One stack trace recorded per function activation record, in reverse
    // order (most recent in idx 0). Only assignment and assert steps ever
    // populate it, so — like output_data — it lives in a lazily-allocated
    // side vector rather than costing 24 bytes inline on the assume/branch/
    // renumber/output steps that never use it. Read through stack_trace(),
    // write through stack_trace_payload().
    std::unique_ptr<std::vector<stack_framet>> stack_trace_box;

    // Discharged assertion expression used for counterexample trace queries.
    // Conversion sets it to the discharged claim for asserts and to true
    // for ignored steps and other non-assume steps; it stays nil for
    // non-ignored assumes and before conversion.
    expr2tc cond_expr;

    // A loop-invariant havoc's assignment: the value lhs held before it, so
    // that a run from the loop's entry state can be encoded (#11027).
    expr2tc havoc_entry;

    // for slicing
    bool ignore;

    // for visibility
    bool hidden;

    // for a --partial-order access: made through an _Atomic lvalue
    bool atomic;

    // for bidirectional search
    unsigned loop_number;

    SSA_stept() : ignore(false), hidden(false), atomic(false)
    {
    }

    // SSA_stept is copied wholesale (e.g. the per-claim local_eq in
    // bmc.cpp), so the unique_ptr payload needs deep-copy semantics.
    // Moves stay default (cheap pointer steal).
    SSA_stept(const SSA_stept &o)
      : source(o.source),
        type(o.type),
        instance(o.instance),
        guard(o.guard),
        lhs(o.lhs),
        rhs(o.rhs),
        original_lhs(o.original_lhs),
        original_rhs(o.original_rhs),
        cond(o.cond),
        cond_neg(o.cond_neg),
        comment(o.comment),
        pointer(o.pointer),
        output_data(
          o.output_data ? std::make_unique<output_datat>(*o.output_data)
                        : nullptr),
        stack_trace_box(
          o.stack_trace_box
            ? std::make_unique<std::vector<stack_framet>>(*o.stack_trace_box)
            : nullptr),
        cond_expr(o.cond_expr),
        havoc_entry(o.havoc_entry),
        ignore(o.ignore),
        hidden(o.hidden),
        atomic(o.atomic),
        loop_number(o.loop_number)
    {
    }
    SSA_stept &operator=(const SSA_stept &o)
    {
      if (this != &o)
        *this = SSA_stept(o); // copy-and-move
      return *this;
    }
    SSA_stept(SSA_stept &&) = default;
    SSA_stept &operator=(SSA_stept &&) = default;

    output_datat &output_payload()
    {
      if (!output_data)
        output_data = std::make_unique<output_datat>();
      return *output_data;
    }

    // Read-only view of the stack trace; empty when none was recorded.
    const std::vector<stack_framet> &stack_trace() const
    {
      static const std::vector<stack_framet> empty;
      return stack_trace_box ? *stack_trace_box : empty;
    }

    std::vector<stack_framet> &stack_trace_payload()
    {
      if (!stack_trace_box)
        stack_trace_box = std::make_unique<std::vector<stack_framet>>();
      return *stack_trace_box;
    }

    void output(const namespacet &ns, std::ostream &out) const;
    void short_output(
      const namespacet &ns,
      std::ostream &out,
      bool show_ignored = false) const;
    void dump() const;
  };

  typedef std::list<SSA_stept> SSA_stepst;
  SSA_stepst SSA_steps;

  /// A step as one claim's slice sees it: the shared step, read only, and a
  /// copy of each field the slicers write. The read-only fields keep
  /// SSA_stept's names, so a slicer reads either alike.
  class sliced_stept
  {
  public:
    explicit sliced_stept(const SSA_stept &step)
      : step(step),
        source(step.source),
        type(step.type),
        instance(step.instance),
        guard(step.guard),
        lhs(step.lhs),
        rhs(step.rhs),
        original_lhs(step.original_lhs),
        havoc_entry(step.havoc_entry),
        comment(step.comment),
        pointer(step.pointer),
        cond(step.cond),
        original_rhs(step.original_rhs),
        ignore(step.ignore),
        hidden(step.hidden)
    {
    }

    const SSA_stept &step;
    const sourcet &source;
    const symex_targett::step_typet &type;
    const irep_idt &instance;
    const expr2tc &guard, &lhs, &rhs, &original_lhs, &havoc_entry;
    const irep_idt &comment;
    const expr2tc &pointer;
    expr2tc cond, original_rhs;
    bool ignore, hidden;

    bool is_assert() const
    {
      return step.is_assert();
    }
    bool is_assignment() const
    {
      return step.is_assignment();
    }
    bool is_branching() const
    {
      return step.is_branching();
    }
  };

  /// The steps \p slice keeps of \p whole, with the slicers' writes. The steps
  /// it cut stay in \p whole, so both must outlive this equation.
  symex_target_equationt(
    const symex_target_equationt &whole,
    const std::vector<sliced_stept> &slice);

  /// Set on an equation built from a claim's slice: every step of the shared
  /// equation, for the passes that also read the steps the slice cut.
  const std::vector<sliced_stept> *claim_slice = nullptr;

  /// Visits every step in order: \p held on each step of SSA_steps, \p cut on
  /// each step the claim slice left in the shared equation. A cut step is
  /// ignored whatever its own ignore says, and must not be written.
  template <class Held, class Cut>
  void for_each_step(Held &&held, Cut &&cut)
  {
    visit_steps(*this, held, cut);
  }
  template <class Held, class Cut>
  void for_each_step(Held &&held, Cut &&cut) const
  {
    visit_steps(*this, held, cut);
  }

  void output(std::ostream &out) const;
  void short_output(std::ostream &out, bool show_ignored = false) const;

  /** I10: no SSA name is defined twice. Returns false, with one error per
   *  offender, when the equation is malformed. Opt-in via
   *  `--double-assign-check`; aborts if an assignment step's lhs is not a
   *  symbol, which is `assignment()`'s precondition. */
  bool check_for_duplicate_assigns() const;

  void clear()
  {
    SSA_steps.clear();
    output_count = 0;
  }

  /// Remove every assertion step.
  virtual void clear_assertions();

  std::shared_ptr<symex_targett> clone() const override
  {
    // SSA_stept's copy constructor deep-copies its unique_ptr payloads, so
    // plain member-wise duplication is safe.
    return std::shared_ptr<symex_targett>(new symex_target_equationt(*this));
  }

  void push_ctx() override;
  void pop_ctx() override;

protected:
  const namespacet &ns;

  bool debug_print;
  bool ssa_trace;
  bool ssa_smt_trace;
  unsigned output_count;

private:
  void debug_print_step(const SSA_stept &step) const;

  template <class Equation, class Held, class Cut>
  static void visit_steps(Equation &eq, Held &held, Cut &cut)
  {
    auto it = eq.SSA_steps.begin();
    if (!eq.claim_slice)
    {
      for (; it != eq.SSA_steps.end(); ++it)
        held(*it);
      return;
    }
    for (const sliced_stept &step : *eq.claim_slice)
    {
      if (step.ignore)
        cut(step.step);
      else
        held(*it++);
    }
  }
};

class runtime_encoded_equationt : public symex_target_equationt
{
public:
  class dual_unsat_exception
  {
  };

  using scratch_solver_factoryt = std::function<std::unique_ptr<smt_convt>()>;

  /// With a @p scratch factory, a question whose cone of influence holds no
  /// pointer is decided in a fresh solver holding only that cone.
  runtime_encoded_equationt(
    const namespacet &_ns,
    smt_convt &conv,
    scratch_solver_factoryt scratch = nullptr);
  ~runtime_encoded_equationt() override;

  void push_ctx() override;
  void pop_ctx() override;

  void clear_assertions() override;

  std::shared_ptr<symex_targett> clone() const override;

  void convert(
    smt_convt &smt_conv,
    assertion_modet mode = assertion_modet::Violated) override;
  void flush_latest_instructions();
  void pre_register_addresses(const goto_functionst &goto_functions);

  tvt ask_solver_question(const expr2tc &question);

  /// True and sets @p verdict when @p question was decided in a scratch solver;
  /// false leaves the persistent solver to decide it.
  bool ask_scratch_solver(const expr2tc &question, tvt &verdict);

  smt_convt &conv;
  struct solver_statet;
  std::unique_ptr<solver_statet> solver_state;
  scratch_solver_factoryt scratch_solver;
  std::list<SSA_stepst::iterator> scoped_end_points;
  SSA_stepst::iterator cvt_progress;
};

extern inline bool operator<(
  const symex_target_equationt::SSA_stepst::const_iterator a,
  const symex_target_equationt::SSA_stepst::const_iterator b)
{
  return &(*a) < &(*b);
}

std::ostream &
operator<<(std::ostream &out, const symex_target_equationt::SSA_stept &step);
std::ostream &
operator<<(std::ostream &out, const symex_target_equationt &equation);

#endif
