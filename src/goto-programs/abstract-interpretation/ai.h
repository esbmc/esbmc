/// \file
/// Abstract Interpretation

#ifndef CPROVER_ANALYSES_AI_H
#define CPROVER_ANALYSES_AI_H

#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <goto-programs/abstract-interpretation/ai_domain.h>
#include <goto-programs/goto_functions.h>
#include <util/base/xml.h>
#include <util/irep/expr.h>

/**
 * This is the basic interface of the abstract interpreter with default
 * implementations of the core functionality.
 *
 * Users of abstract interpreters should use the interface given by this class.
 * It breaks into three categories:
 *
 * 1. Running an analysis, via operator() overloads
 * 2. Accessing the results of an analysis, by looking up the state map
 * 3. Outputting the results of the analysis;
 */
/// The first argument a body-less call that symex models may write through,
/// or none.
std::optional<size_t> first_written_argument(const irep_idt &callee);

/// Whether evaluating \p instruction runs a printf, whose %n conversion writes
/// through its argument.
bool contains_printf(const goto_programt::instructiont &instruction);

/// The functions whose address reachable code takes: those a call through a
/// function pointer may enter.
std::set<irep_idt> address_taken_functions(const goto_functionst &functions);

class ai_baset
{
public:
  typedef ai_domain_baset statet;

  ai_baset() = default;

  /**
   * @brief Run analysis over Program
   *
   * @param goto_program prograam under analysis
   * @param ns current namespace
   */
  void operator()(const goto_programt &goto_program, const namespacet &ns)
  {
    goto_functionst goto_functions;
    initialize(goto_program);
    entry_state(goto_program);
    fixedpoint(goto_program, goto_functions, ns);
    finalize();
  }

  /**
   * @brief Run analysis over Module (Goto Functions)
   *
   * @param goto_functions functions under analysis
   * @param ns current namespace
   */
  void operator()(const goto_functionst &goto_functions, const namespacet &ns)
  {
    initialize(goto_functions, ns);
    entry_state(goto_functions);
    fixedpoint(goto_functions, ns);
    finalize();
  }

  // TODO: add history (for widening!)

  virtual std::unique_ptr<statet>
  abstract_state_before(goto_programt::const_targett l) const = 0;

  /// Resets the domain
  virtual void clear()
  {
  }

  /// goto_programt::get_successors gives an ASSERT whose guard is false no
  /// successor, as though a violation ended the run. Symex continues past a
  /// failed assertion, so a run that checks claims beyond one
  /// (--multi-property, coverage) must set this, or the states that follow
  /// the violation are missing from every invariant computed here.
  bool continue_past_failed_assertions = false;

  /// Lets a call through a function pointer enter, from the state of the call,
  /// every function whose address is taken and that fits the pointer's type
  /// (see build_pointer_calls). Otherwise the call loses the state where it
  /// returns, and those functions are entered from an unknown one. A target
  /// without a body is assumed to have no effect, so a client must rule out
  /// those that symex models.
  bool enter_pointer_calls = false;

  virtual void
  output(const goto_functionst &goto_functions, std::ostream &out) const;

  /// The DECLs and parameters of @p caller when it shares a call-graph cycle
  /// with @p callee, so a nested activation of @p caller, whose locals have the
  /// same symbols, may have left its own values in the state at the return
  /// site; nullptr otherwise.
  const std::vector<expr2tc> *
  reentered_locals(const irep_idt &caller, const irep_idt &callee) const;

  /// What a function, and every function it calls, may write.
  struct writest
  {
    std::unordered_set<irep_idt, irep_id_hash> symbols;
    /// Through a pointer, which reaches only the symbols whose address is
    /// taken.
    bool through_pointer = false;
    /// Through a function pointer: anything.
    bool anything = false;
  };
  const writest &writes_of(const irep_idt &function) const
  {
    return function_writes.at(function);
  }

  /// The locals and parameters of @p function that only its own frame can
  /// write: no code takes their address and no other function names them.
  const std::vector<irep_idt> &private_locals_of(const irep_idt &function) const
  {
    return private_locals.at(function);
  }

  /// The symbols whose address the analysed functions take, the only ones a
  /// write through a pointer can change; nullptr when one program was analysed
  /// on its own.
  const std::unordered_set<irep_idt, irep_id_hash> *address_taken() const
  {
    return taken ? &*taken : nullptr;
  }

  /// The function whose body holds the FUNCTION_CALL @p call.
  const irep_idt &function_of(goto_programt::const_targett call) const
  {
    return call_site_function.at(&*call);
  }

  /// The function @p call enters: one of pointer_calls for a call through a
  /// pointer, or pointer_call_id if that is empty.
  const irep_idt &callee_of(const code_function_call2t &call) const;

protected:
  void find_call_cycles(const goto_functionst &goto_functions);
  void find_writes(const goto_functionst &goto_functions);
  void build_pointer_calls(
    const goto_functionst &goto_functions,
    const namespacet &ns);
  void build_pointer_call(
    goto_functiont &pointer_call,
    const std::vector<irep_idt> &targets,
    const goto_functionst &goto_functions);

  std::unordered_map<const goto_programt::instructiont *, irep_idt>
    call_site_function;
  static const irep_idt pointer_call_id;
  /// The bodies that calls through a function pointer enter, one for each list
  /// of targets: it calls any one of them, or none. Empty unless
  /// enter_pointer_calls.
  std::map<irep_idt, goto_functiont> pointer_calls;
  /// The one of pointer_calls that a call of an expression of this type enters.
  std::unordered_map<type2tc, irep_idt, type2_hash> pointer_call_of;
  /// The functions each function may call.
  std::unordered_map<irep_idt, std::set<irep_idt>, irep_id_hash> callees;
  std::unordered_map<irep_idt, unsigned, irep_id_hash> call_cycle;
  std::unordered_map<irep_idt, std::vector<expr2tc>, irep_id_hash>
    function_locals;
  std::unordered_map<irep_idt, writest, irep_id_hash> function_writes;
  std::unordered_map<irep_idt, std::vector<irep_idt>, irep_id_hash>
    private_locals;
  std::optional<std::unordered_set<irep_idt, irep_id_hash>> taken;
  bool pointer_call_reached = false;

  // overload to add a factory
  virtual void initialize(const goto_programt &);
  virtual void initialize(const goto_functiont &);
  virtual void initialize(const goto_functionst &, const namespacet &);

  // override to add a cleanup step after fixedpoint has run
  virtual void finalize();

  void entry_state(const goto_programt &);
  void entry_state(const goto_functionst &);

  /* The fixedpoint is computed through a Work set algorithm which
   * consists in adding nodes that have changed with the current merge
   */
  // the work-queue is sorted by location number
  typedef std::unordered_map<unsigned, goto_programt::const_targett>
    working_sett;

  goto_programt::const_targett get_next(working_sett &working_set);

  void
  put_in_working_set(working_sett &working_set, goto_programt::const_targett l)
  {
    working_set.insert(
      std::pair<unsigned, goto_programt::const_targett>(l->location_number, l));
  }

  // true = found something new
  bool fixedpoint(
    const goto_programt &goto_program,
    const goto_functionst &goto_functions,
    const namespacet &ns);

  virtual void
  fixedpoint(const goto_functionst &goto_functions, const namespacet &ns) = 0;

  void sequential_fixedpoint(
    const goto_functionst &goto_functions,
    const namespacet &ns);

  // Visit performs one step of abstract interpretation from location l
  // Depending on the instruction type it may compute a number of "edges"
  // or applications of the abstract transformer
  // true = found something new
  bool visit(
    goto_programt::const_targett l,
    working_sett &working_set,
    const goto_programt &goto_program,
    const goto_functionst &goto_functions,
    const namespacet &ns);

  // function calls
  bool do_function_call_rec(
    goto_programt::const_targett l_call,
    goto_programt::const_targett l_return,
    const expr2tc &function,
    const goto_functionst &goto_functions,
    const namespacet &ns);

  bool do_function_call(
    goto_programt::const_targett l_call,
    goto_programt::const_targett l_return,
    const goto_functionst &goto_functions,
    const goto_functiont &goto_function,
    const namespacet &ns);

  // abstract methods

  virtual bool merge(
    const statet &src,
    goto_programt::const_targett from,
    goto_programt::const_targett to) = 0;
  virtual statet &get_state(goto_programt::const_targett l) = 0;
  virtual const statet &find_state(goto_programt::const_targett l) const = 0;
  virtual std::unique_ptr<statet> make_temporary_state(const statet &s) = 0;
};

// domainT is expected to be derived from ai_domain_baseT
template <typename domainT>
class ait : public ai_baset
{
public:
  // constructor
  ait() : ai_baset()
  {
  }

  domainT &operator[](goto_programt::const_targett l)
  {
    typename state_mapt::iterator it = state_map.find(l);
    if (it == state_map.end())
      throw "failed to find state";

    return it->second;
  }

  bool target_is_mapped(goto_programt::const_targett l) const
  {
    return state_map.count(l) != 0;
  }

  const domainT &operator[](goto_programt::const_targett l) const
  {
    typename state_mapt::const_iterator it = state_map.find(l);
    if (it == state_map.end())
      throw "failed to find state";

    return it->second;
  }

  std::unique_ptr<statet>
  abstract_state_before(goto_programt::const_targett t) const override
  {
    typename state_mapt::const_iterator it = state_map.find(t);
    if (it == state_map.end())
    {
      std::unique_ptr<statet> d = std::make_unique<domainT>();
      assert(d->is_bottom());
      return d;
    }

    return std::make_unique<domainT>(it->second);
  }

  void clear() override
  {
    state_map.clear();
    ai_baset::clear();
  }

  typedef std::unordered_map<
    goto_programt::const_targett,
    domainT,
    const_target_hash,
    pointee_address_equalt>
    state_mapt;
  state_mapt state_map;

protected:
  // this one creates states, if need be
  virtual statet &get_state(goto_programt::const_targett l) override
  {
    return state_map[l]; // calls default constructor
  }

  // this one just finds states
  const statet &find_state(goto_programt::const_targett l) const override
  {
    return (*this)[l];
  }

  bool merge(
    const statet &src,
    goto_programt::const_targett from,
    goto_programt::const_targett to) override
  {
    statet &dest = get_state(to);
    return static_cast<domainT &>(dest).merge(
      static_cast<const domainT &>(src), from, to);
  }

  std::unique_ptr<statet> make_temporary_state(const statet &s) override
  {
    return std::make_unique<domainT>(static_cast<const domainT &>(s));
  }

  void fixedpoint(const goto_functionst &goto_functions, const namespacet &ns)
    override
  {
    sequential_fixedpoint(goto_functions, ns);
  }

private:
  // to enforce that domainT is derived from ai_domain_baset
  void dummy(const domainT &s)
  {
    const statet &x = s;
    (void)x;
  }
};

#endif // CPROVER_ANALYSES_AI_H
