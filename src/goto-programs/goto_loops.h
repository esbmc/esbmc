#ifndef GOTO_PROGRAMS_GOTO_LOOPS_H_
#define GOTO_PROGRAMS_GOTO_LOOPS_H_

#include <goto-programs/goto_functions.h>
#include <goto-programs/loopst.h>
#include <util/irep/std_types.h>
#include <functional>
#include <unordered_map>
#include <optional>
#include <unordered_set>

/// True for symbols that name genuine user storage — excludes ESBMC
/// internals, return-value temporaries, k-induction-generated names, etc.
/// Defined in goto_loops.cpp; declared here so the k-induction pass can
/// reuse it when filtering value-set objects (issue #5230).
bool check_var_name(const expr2tc &expr);

/// The instructions that can follow \p from. A run may go on past a failed
/// assertion (--multi-property, #7900).
std::vector<goto_programt::const_targett>
successors_of(const goto_programt &program, goto_programt::const_targett from);

/// The instructions of the loop through \p head, whose back edge \p latch is
/// one of: those on a path from the head back to it. Code on an exit path is
/// not among them, wherever the program lays it out, and a body block laid out
/// past the back edge is (#11364). A failed assertion does not end a path.
std::unordered_set<const goto_programt::instructiont *> loop_members(
  const goto_programt &program,
  goto_programt::const_targett head,
  goto_programt::const_targett latch);

/// The intrinsic symex runs to havoc whole every object a pointer may reach.
expr2tc havoc_object_function();

/// The instructions of \p program from which a path reaches \p head.
std::unordered_set<const goto_programt::instructiont *> instructions_reaching(
  const goto_programt &program,
  goto_programt::const_targett head);

/// Calls \p f with \p e and each expression inside it.
void for_each_subexpr(
  const expr2tc &e,
  const std::function<void(const expr2tc &)> &f);

/// Whether \p code allocates; on the stack too unless \p heap_only.
bool allocates(const expr2tc &code, bool heap_only = false);

/// Whether \p code frees heap memory, as a realloc may.
bool frees(const expr2tc &code);

/// Whether a value of \p type can hold a data address. CIL computes field
/// addresses in integers, `(unsigned long)p + off`, so a pointer-wide integer
/// can, unless \p wide_integers is unset.
bool carries_address(const type2tc &type, bool wide_integers = true);

/// What \p instr reads, and the variable it assigns whole, if any. A DEAD
/// reads nothing.
void reads_and_assigns(
  const goto_programt::instructiont &instr,
  std::vector<irep_idt> &reads,
  irep_idt &assigned);

/// The parameters of \p callee and the variables its body declares.
std::unordered_set<irep_idt, irep_id_hash>
local_names(const goto_functiont &callee);

/// The stores that may change a pointer kept in memory.
struct pointer_storest
{
  /// One to a variable that a pointer may reach.
  bool named = false;
  /// One through a pointer, which may change any such variable.
  bool reached = false;

  /// Adds a store to \p target; \p unaliased are the variables no pointer
  /// reaches.
  void add(
    const expr2tc &target,
    const std::unordered_set<irep_idt, irep_id_hash> &unaliased);
};

/// Which instructions of a loop its writes are collected over.
enum class loop_walkt
{
  /// Every instruction from its head to its back edge.
  span,
  /// loop_members.
  members,
  /// Those in the span on a cycle through the head: code on an exit path,
  /// such as a return block laid out in the span, never reaches another
  /// iteration.
  cycling
};

class goto_loopst
{
protected:
  irep_idt function_name;
  goto_functionst &goto_functions;
  goto_functiont &goto_function;
  loop_walkt writes;
  /// The strongly connected component of each instruction of the body, once
  /// a cycling walk needs it.
  std::optional<std::unordered_map<const goto_programt::instructiont *, size_t>>
    components;

  typedef std::list<loopst> function_loopst;
  function_loopst function_loops;

  /// Per-callee summary: the leaf symbols (post check_var_name filtering)
  /// that walking the callee's body would contribute to the current loop.
  /// Cached across loops in the same goto_loopst instance so two loops
  /// in the *same* outer function don't re-walk a shared helper.
  ///
  /// Scope is intentionally per-instance (one goto_loopst per analysed
  /// function), not per-program: goto_k_induction constructs a fresh
  /// instance per outer function, and promoting the cache to a static
  /// would need invalidation across the goto-program rewrites that
  /// happen between functions.
  struct function_summaryt
  {
    loopst::loop_varst modified;
    loopst::loop_varst unmodified;
    /// True iff the callee writes an array element through a pointer, which
    /// havocking through the call's arguments cannot cover (#5224).
    bool modifies_pointer_array = false;
    /// True iff the callee writes through a dereference.
    /// See loopst::set_writes_through_pointer and issue #7478.
    bool writes_through_pointer = false;
    /// True iff the callee may write through a pointer it was not handed, so
    /// havocing the pointees of the call's arguments misses the write.
    bool pointer_write_unresolvable = false;
    /// The pointers the callee writes through, in its own scope, and whether
    /// it writes through one it cannot name. See loopst::add_written_pointer.
    loopst::loop_varst written_pointers;
    bool unnamed_write = false;
    /// The pointers outside its own variables that the callee may change.
    pointer_storest pointer_stores;
    /// The variables whose address the callee takes.
    std::unordered_set<irep_idt, irep_id_hash> address_taken;

    void record_write(const expr2tc &lhs);
    void bind_arguments(
      const goto_functiont &callee,
      const std::vector<expr2tc> &arguments);
    /// Drop the callee's parameters and locals: out of scope at the call, so
    /// the caller's loop neither writes nor reads them (#11385).
    void drop_callee_locals(const goto_functiont &callee);
  };
  std::unordered_map<irep_idt, function_summaryt, irep_id_hash>
    function_summary_cache;

  void create_function_loop(
    goto_programt::instructionst::iterator loop_head,
    goto_programt::instructionst::iterator loop_exit);

  void get_modified_variables(
    goto_programt::instructionst::iterator instruction,
    function_loopst::iterator loop,
    std::vector<irep_idt> &function_name);

  /// Compute (or fetch the cached) summary of `fname`. `in_progress` is the
  /// stack of callees currently being expanded; if a re-entry is detected
  /// the walk is cut (matches the legacy in-place behaviour). Returns true
  /// when the resulting summary is complete (no cycle-cut along the way);
  /// only complete summaries are cached.
  bool compute_function_summary(
    const irep_idt &fname,
    std::vector<irep_idt> &in_progress,
    function_summaryt &out);

  static void
  merge_summary(const function_summaryt &from, function_summaryt &out);

  static void note_pointer_write(
    const expr2tc &target,
    function_summaryt &local,
    std::vector<expr2tc> &written_ptrs);

  /// Record a write through \p ptr by a call that symex runs.
  static void note_intrinsic_write(
    const expr2tc &ptr,
    function_summaryt &local,
    std::vector<expr2tc> &written_ptrs);

  /// Record the output of a sprintf call, unless it goes to one of the
  /// callee's own variables, \p locals.
  static void note_printed_write(
    const goto_programt::instructiont &instr,
    const std::unordered_set<irep_idt, irep_id_hash> &locals,
    function_summaryt &local,
    std::vector<expr2tc> &written_ptrs);

  /// Fold a call inside a callee into that callee's summary. Returns false
  /// when the summary is incomplete, as compute_function_summary does.
  bool summarise_call(
    const code_function_call2t &call,
    std::vector<irep_idt> &in_progress,
    function_summaryt &local,
    std::vector<expr2tc> &written_ptrs,
    const std::unordered_set<irep_idt, irep_id_hash> &locals);

  static void apply_callee_summary(
    loopst &loop,
    const function_summaryt &summary,
    const code_function_call2t &call);

  /// Collect the leaf symbols of `expr` into `out`, applying check_var_name.
  void collect_loop_symbols(const expr2tc &expr, loopst::loop_varst &out) const;

  /// Walk an assignment LHS, classifying each leaf symbol: storage that
  /// is actually written goes to `modified`, sub-expressions used to
  /// locate that storage (pointer in `*p`, index in `arr[i]`) go to
  /// `unmodified`. Sets `modifies_pointer_array` when the write is to an
  /// array element reached through a pointer (issue #5224).
  void collect_lhs_symbols(const expr2tc &expr, function_summaryt &out) const;

  void add_loop_var(loopst &loop, const expr2tc &expr, bool is_modified);

public:
  goto_loopst(
    const irep_idt &_function_name,
    goto_functionst &_goto_functions,
    goto_functiont &_goto_function,
    loop_walkt _writes = loop_walkt::span)
    : function_name(_function_name),
      goto_functions(_goto_functions),
      goto_function(_goto_function),
      writes(_writes)
  {
    find_function_loops();
  }

  void find_function_loops();
  void dump() const;

  const function_loopst &get_loops() const
  {
    return function_loops;
  }

  function_loopst &get_loops()
  {
    return function_loops;
  }
};

#endif /* GOTO_PROGRAMS_GOTO_LOOPS_H_ */
