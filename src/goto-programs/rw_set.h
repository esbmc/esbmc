#ifndef CPROVER_GOTO_PROGRAMS_RW_SET
#define CPROVER_GOTO_PROGRAMS_RW_SET

#include <pointer-analysis/value_sets.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2_guard.h>
#include <util/symtab/namespace.h>
#include <util/irep/std_code.h>
#include <unordered_set>

/// Whether a call runs a function body at this instruction; rw_sett reads
/// what a body-less callee's arguments point to at the call site instead.
bool call_runs_body(const expr2tc &code, const namespacet &ns);

/// The pthread operational models take their locks inside atomic regions;
/// flagging those writes, or the thread and mutex handles passed to them, would
/// make every lock and join an interleaving point.
bool is_sync_primitive(const irep_idt &function);

/// Whether the lvalue \p access is, or lies in, an _Atomic object. Reads the
/// types from the symbol table, since the IREP2 round trip drops `#atomic`.
bool accesses_atomic_object(const expr2tc &access, const namespacet &ns);

/// The index of the byte that stands for the whole range a memory function
/// accesses. The race instrumentation gives it a nondeterministic value, so
/// checking this one byte checks each byte of the range.
expr2tc race_byte_index();

class rw_sett
{
public:
  struct entryt
  {
    irep_idt object;
    bool r, w, deref, atomic;
    // The access happens only when `guard` holds, e.g. not for a length of 0.
    bool guarded;
    guard2tc guard;
    expr2tc original_expr;

    entryt() : r(false), w(false), deref(false), atomic(false), guarded(false)
    {
    }

    const guard2tc &get_guard() const
    {
      return guard;
    }

    std::string get_comment() const
    {
      std::string result;
      if (w)
        result = "W/W";
      else
        result = "R/W";

      result += " data race on " + id2string(object);

      return result;
    }
  };

  // One statement can access several parts of an object, as in `d[2] = d[0]`,
  // so an object has one entry per distinct accessed expression and guard.
  typedef std::unordered_multimap<irep_idt, entryt, irep_id_hash> entriest;
  entriest entries;

  // Set of non-static local symbols whose address is taken somewhere in the
  // program. Such locals may alias a pointer handed to another thread, so they
  // remain race-eligible even when accessed directly by name (issue #4424).
  // When null, no local is treated as shared (legacy behaviour).
  typedef std::unordered_set<irep_idt, irep_id_hash> shared_localst;

  void compute(const expr2tc &expr);

  rw_sett(
    const namespacet &_ns,
    goto_programt::const_targett _target,
    const shared_localst *_shared_locals = nullptr)
    : ns(_ns), target(_target), shared_locals(_shared_locals)
  {
  }

  rw_sett(
    const namespacet &_ns,
    goto_programt::const_targett _target,
    const expr2tc &expr,
    const shared_localst *_shared_locals = nullptr)
    : ns(_ns), target(_target), shared_locals(_shared_locals)
  {
    compute(expr);
  }

  /// Whether another thread can change the value of \p expr without a race
  /// being reported on what it reads: it reads an _Atomic object, or a shared
  /// index or pointer, which read_write_rec does not record.
  bool may_change_unreported(const expr2tc &expr) const;

  void read_rec(const expr2tc &expr)
  {
    read_write_rec(expr, true, false, "", guard2tc(), expr2tc());
  }

  void read_rec(
    const expr2tc &expr,
    const guard2tc &guard,
    const expr2tc &original_expr)
  {
    read_write_rec(expr, true, false, "", guard, original_expr);
  }

protected:
  /// The entry of \p object accessed as \p access under \p guard.
  entryt &find_or_add_entry(
    const irep_idt &object,
    const expr2tc &access,
    const guard2tc &guard);

  const namespacet &ns;
  const goto_programt::const_targett target;
  const shared_localst *shared_locals;
  bool guarded = false;

  void access_byte(
    const expr2tc &ptr,
    const expr2tc &index,
    const expr2tc &condition,
    bool r,
    bool w);
  void memory_function(const code_function_call2t &call);
  void printf_strings(const code_printf2t &code);
  void discarded_value(const expr2tc &expr, bool is_cpp);

  void assign(const expr2tc &lhs, const expr2tc &rhs);

  void read_write_rec(
    const expr2tc &expr,
    bool r,
    bool w,
    const std::string &suffix,
    const guard2tc &guard,
    const expr2tc &original_expr,
    bool dereferenced = false);
};

#define forall_rw_set_entries(it, rw_set)                                      \
  for (rw_sett::entriest::const_iterator it = (rw_set).entries.begin();        \
       it != (rw_set).entries.end();                                           \
       it++)

#endif
