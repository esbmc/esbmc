#ifndef CPROVER_GOTO_SYMEX_SYMEX_TARGET_H
#define CPROVER_GOTO_SYMEX_SYMEX_TARGET_H

#include <goto-programs/goto_program.h>
#include <util/irep/expr.h>
#include <irep2/irep2_guard.h>
#include <irep2/irep2.h>
#include <util/symtab/symbol.h>
#include <vector>

class stack_framet;

class symex_targett
{
public:
  virtual ~symex_targett() = default;

  // The kind of an SSA step, and of the counterexample step built from it.
  enum step_typet
  {
    ASSIGNMENT,
    ASSUME,
    ASSERT,
    OUTPUT,
    SKIP,
    RENUMBER,
    BREANCHING,
    // --partial-order events (#10990): they add nothing to the formula
    // themselves; the memory-model pass orders them.
    SHARED_READ,
    SHARED_WRITE,
    SPAWN,
    JOIN,
    ATOMIC_BEGIN,
    ATOMIC_END,
    LOCK,
    UNLOCK,
    // A pthread_mutex_trylock that found its mutex held.
    BUSY,
    // A pthread_rwlock_rdlock: it excludes write locks only.
    RDLOCK,
    // A pthread_rwlock_tryrdlock that found its rwlock write-locked.
    RDBUSY,
    HALT
  };

  struct sourcet
  {
    unsigned thread_nr;
    goto_programt::const_targett pc;
    const goto_programt *prog;
    bool is_set;

    sourcet() : thread_nr(0), prog(nullptr), is_set(false)
    {
    }

    sourcet(goto_programt::const_targett _pc, const goto_programt *_prog)
      : thread_nr(0), pc(_pc), prog(_prog), is_set(true)
    {
      is_set = true;
    }
  };

  // write to a variable - lhs must be a symbol. \p havoc_entry is nil unless
  // the write is a loop-invariant havoc, where it is the value lhs held before.
  virtual void assignment(
    const expr2tc &guard,
    const expr2tc &lhs,
    const expr2tc &original_lhs,
    const expr2tc &rhs,
    const expr2tc &original_rhs,
    const sourcet &source,
    std::vector<stack_framet> stack_trace,
    const bool hidden,
    unsigned loop_number,
    const expr2tc &havoc_entry) = 0;

  // record output
  virtual void output(
    const expr2tc &guard,
    const sourcet &source,
    const std::string &fmt,
    const std::list<expr2tc> &args) = 0;

  virtual void branching(
    const expr2tc &guard,
    const expr2tc &cond,
    const sourcet &source,
    const bool hidden,
    unsigned loop_number) = 0;
  // record an assumption
  virtual void assumption(
    const expr2tc &guard,
    const expr2tc &cond,
    const sourcet &source,
    unsigned loop_number) = 0;

  // record an assertion
  /// \p cond_neg is `exec_guard -> !(guard -> claim)`, so a probe can ask
  /// whether some execution avoids the violation, by holding the claim or by
  /// leaving its path untaken, in the encoding the violation query uses
  /// (issues #7585, #10642). \p pointer is the source-level pointer a
  /// dereference check is about, nil for any other claim.
  virtual void assertion(
    const expr2tc &guard,
    const expr2tc &cond,
    const expr2tc &cond_neg,
    const std::string &msg,
    std::vector<stack_framet> stack_trace,
    const sourcet &source,
    unsigned loop_number,
    const irep_idt &instance,
    const expr2tc &pointer) = 0;

  /// Record a --partial-order event. \p symbol is the SSA symbol a shared
  /// read or write accesses, the thread id a spawn creates or a join waits
  /// for, and nil for an atomic-section event or a halt. A write that updates
  /// part of an object also reads it: \p old names the value it updates.
  /// \p footprint is the element or field of the object the access touches,
  /// with its indices renamed, or nil for all of it; for a lock event on a
  /// heap object, the byte offset of the mutex it names. \p touches is when an
  /// access through a pointer that may reach several objects reaches this
  /// one, or nil if it always does.
  virtual void event(
    const expr2tc &guard,
    step_typet type,
    const expr2tc &symbol,
    const sourcet &source,
    const expr2tc &old = expr2tc(),
    const expr2tc &footprint = expr2tc(),
    const expr2tc &touches = expr2tc()) = 0;

  // Renumber the pointer object of a given symbol
  virtual void renumber(
    const expr2tc &guard,
    const expr2tc &symbol,
    const expr2tc &size,
    const sourcet &source) = 0;

  /**
   * @brief Replaces trace symbols from expression with their values
   *
   * For example, for a trace `a0 = nondet_symbol(0); a1 = a0 + 1; guard = a1 >
   * 5)` calling this function with "guard" will result in:
   *
   * - keep_local_variables(true): a1 > 5
   * - keep_local_variables(false): nondet_symbol(0) + 1 > 5
   *
   * @param expr
   * @param keep_local_variables
   */
  virtual void reconstruct_symbolic_expression(
    expr2tc &expr,
    bool keep_local_variables) const = 0;

  // Abstract method, with the purpose of duplicating a symex_targett from the
  // subclass.
  virtual std::shared_ptr<symex_targett> clone() const = 0;

  virtual void push_ctx() = 0;
  virtual void pop_ctx() = 0;
};

class stack_framet
{
public:
  stack_framet(const irep_idt &func, const symex_targett::sourcet &__src)
    : function(func), _src(__src), src(&_src)
  {
  }
  stack_framet(const irep_idt &func) : function(func), src(nullptr)
  {
  }

  stack_framet &operator=(const stack_framet &) = default;
  stack_framet(const stack_framet &ref)
  {
    *this = ref;
    if (src != nullptr)
      src = &_src;
  }

  bool _cmp(const stack_framet &ref) const
  {
    if (function != ref.function)
      return false;
    if (src == nullptr && ref.src == src)
      return true;
    if (src == nullptr || ref.src == nullptr)
      return false;

    return src->pc->location_number == ref.src->pc->location_number;
  }

  irep_idt function;
  symex_targett::sourcet _src;
  const symex_targett::sourcet *src;
};

bool operator<(
  const symex_targett::sourcet &a,
  const symex_targett::sourcet &b);

// Can't remember how to get address of operator== defined inside class
inline bool operator==(const stack_framet &a, const stack_framet &b)
{
  return a._cmp(b);
}

#endif
