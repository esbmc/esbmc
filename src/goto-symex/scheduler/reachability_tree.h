#ifndef REACHABILITY_TREE_H_
#define REACHABILITY_TREE_H_

#include <deque>
#include <map>
#include <set>
#include <goto-programs/goto_program.h>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/engine/split_structs.h>
#include <goto-symex/state/renaming.h>
#include <goto-symex/equation/symex_target_equation.h>

#include <unordered_map>
#include <unordered_set>
#include <util/message/message.h>
#include <util/config/options.h>

/** White-list of ESBMC internal symbol names that must never be treated as
 *  race-eligible user globals. */
inline bool is_esbmc_internal_symbol(const std::string &n)
{
  return n == "c:@__ESBMC_alloc" || n == "c:@__ESBMC_alloc_size" ||
         n == "c:@__ESBMC_is_dynamic" ||
         n == "c:@__ESBMC_blocked_threads_count" ||
         n == "c:@__ESBMC_rounding_mode" ||
         n.find("c:pthread_lib") != std::string::npos;
}

/**
 *  Explores the interleavings of a multi-threaded program.
 *  Runs an execution_statet and, at each context-switch point it reports, tries
 *  to interleave threads in all possible ways.
 *
 *  Its main state is an ordered sequence of exploration_framet, each pairing an
 *  execution_statet (the program state at a context-switch point) with a
 *  scheduler_framet that tracks which switches from that point have already
 *  been explored. The sequence is a std::list because we hand out iterators
 *  that must stay valid across insertions and erasures elsewhere in it.
 *
 *  The algorithm is to run until the program completes and feed the trace
 *  to the caller. From then on, when asked to generate a new trace we:
 *
 *    -# Pop the final exploration frame.
 *    -# Move to the new final frame on the stack.
 *    -# Inspect whether we've explored all switches from this state.
 *       If yes, go to step 1.
 *    -# Pick a context switch to take from the current state and mark it
 *       explored on the frame's scheduler.
 *    -# Push a fresh exploration frame: a clone of the execution state
 *       paired with a default scheduler_framet sized to the new thread
 *       count.
 *    -# In the new top frame, switch to the chosen thread and continue
 *       symbolic execution from there.
 *
 *  This is a depth-first search. --partial-order instead runs each thread once
 *  and lets the solver order the shared accesses.
 */

class reachability_treet
{
public:
  /**
   *  @param goto_functions GOTO functions to operate over. Must contain main.
   *  @param ns Namespace to operate in
   *  @param opts Options to work with.
   *  @param target Target to listen in on assigns/asserts/assumes. Is cloned,
   *         and may be of a subclass that does more than collect them.
   *  @param context Context to operate in.
   */
  reachability_treet(
    goto_functionst &goto_functions,
    const namespacet &ns,
    optionst &opts,
    std::shared_ptr<symex_targett> target,
    contextt &context);

  virtual ~reachability_treet() = default;

  /** Start a new exploration of the goto functions we're operating over. To be
   *  called when the previous exploration using this object has completed. */
  void setup_for_new_explore();

  /**
   *  Return the execution_statet being explored.
   *  Only valid while exploration_frames is non-empty.
   */
  execution_statet &get_cur_state();
  const execution_statet &get_cur_state() const;

  /**
   *  Walk back up exploration_frames to a context switch that hasn't yet been
   *  explored, as described in reachability_treet, and take it.
   *  @return True if there are more states to be explored
   */
  bool reset_to_unexplored_state();

  /**
   *  Permitted number of context switches to take, set with --context-bound; -1
   *  for no limit. Paths with more context switches are not explored.
   */
  int get_CS_bound() const;

  /**
   *  Ask the user which context switch to take, for --interactive-ileaves.
   *  Prints each thread's stack trace, and asks again if the chosen thread
   *  cannot be run.
   *  @return Thread ID to switch to, or the number of threads if none can be
   *  run.
   */
  int get_ileave_direction_from_user() const;

  /**
   *  Determine if a thread can be run: it has not already been explored from
   *  this frame, has not ended, has a non-empty call stack, and is not the
   *  monitor thread.
   *  @param tid Thread ID to switch to
   *  @param quiet If false, print why the thread is blocked, for
   *         get_ileave_direction_from_user
   *  @return True if thread is viable; false otherwise.
   */
  bool check_thread_viable(unsigned int tid, bool quiet) const;

  /** Mark the active thread as already explored in the current scheduler frame.
   */
  void mark_active_thread_explored();

  /**
   *  Check whether the current state's hash was already seen, with at least as
   *  many context switches left if there is a context bound.
   *  @return True if this state need not be explored again
   */
  bool check_for_hash_collision() const;

  /**
   *  After a hash collision, ensure that no further paths from this context
   *  switch are explored.
   */
  void post_hash_collision_cleanup();

  /** Add the current state's hash to the seen set. */
  void update_hash_collision_set();

  /**
   *  Remove the current state's hash from the seen set. Used when a transition
   *  is pruned by MPOR after its state hash has already been recorded, so that
   *  the seen set reflects the state explored before the pruned transition
   *  rather than the pruned state itself.
   */
  void remove_hash_collision_entry();

  /**
   *  Switch to next_thread_id in a new exploration frame, if it names a thread:
   *  steps 5 and 6 of the reachability_treet algorithm. Choosing a switch and
   *  taking it are separate, to avoid switching with inconsistent state.
   */
  void create_next_state();

  /**
   *  Find a context switch that could be taken, and take it: steps 4-6 of the
   *  reachability_treet algorithm.
   *  @return True if context switch was generated and taken
   */
  bool step_next_state();

  /**
   *  Pick the thread to switch to next, from the user under
   *  --interactive-ileaves.
   *  @param ex_state Execution state to analyse for switch direction
   *  @return ID of the thread to switch to, or the number of threads if none
   *          can be scheduled.
   */
  unsigned int decide_ileave_direction(execution_statet &ex_state);

  /**
   *  Print every thread's stack trace at each context switch point, for
   *  debugging: it shows how the current interleaving was reached.
   */
  void print_ileave_trace() const;

  /** Have we generated a full program trace? @see has_complete_formula */
  bool is_has_complete_formula();

  /**
   *  Move to the exploration frame after the current one. If there is none, try
   *  to create one; if that fails too, the trace is complete.
   */
  void switch_to_next_execution_state();

  // Interface for bmc operation goes here

  /**
   *  Explore a new thread interleaving.
   *  @return A symex_resultt recording the trace that we just generated.
   */
  goto_symext::symex_resultt get_next_formula();

  /**
   *  Run threads in --partial-order manner (#10990): each thread runs to
   *  completion, main first and then each spawned thread in creation order,
   *  with no context switch and no backtracking.
   *  @return Symex result holding every thread's steps and events
   */
  goto_symext::symex_resultt generate_partial_order_formula();

  /** --partial-order: what each shared global pointer, by name, was seen to
   *  point to at its writes, kept across the symex passes. A pass is stale
   *  if a write added a target after a read of the pointer had missed it. */
  struct partial_order_pointerst
  {
    std::map<irep_idt, std::set<expr2tc>> targets;
    std::set<irep_idt> read;
    bool stale = false;
    /// The heap objects some pointer's targets name. Their accesses are
    /// events.
    std::set<irep_idt> heap;
    /// The heap objects this pass has allocated so far, and the thread that
    /// allocated each.
    std::map<irep_idt, unsigned> allocated;
    /// Where this pass freed a heap object before allocating it, if it did.
    std::string free_before_allocation;
    /// Each heap object, by name, as its allocation typed it.
    std::map<irep_idt, expr2tc> heap_objects;
  } partial_order_pointers;

  /** Wrapper around reset_to_unexplored_state.
   *  @return True if there is another state to be explored
   */
  bool setup_next_formula();

  /**
   *  Tell whether setup_next_formula would find another schedule, without
   *  taking it. Call it after get_next_formula or setup_next_formula.
   */
  bool has_unexplored_schedule();

  /** GOTO functions we're operating over. */
  goto_functionst &goto_functions;
  /** Context we're operating upon */
  contextt &permanent_context;
  /** Whether the current interleaving is complete: no further context switch
   *  can be taken from it. Other interleavings may remain to be explored. */
  bool has_complete_formula;
  /** State hashing is enabled */
  bool state_hashing;
  /** --direct-interleavings: intrinsics in the program dictate the
   *  interleavings; perform no exploration. */
  bool directed_interleavings;
  /** Namespace we're operating in */
  const namespacet &ns;
  /** Options that are enabled */
  optionst &options;
  /** --context-bound cut an available switch: the schedule space was truncated
   *  rather than exhausted (issue #6480). */
  bool cs_bound_pruned;

  /** Why the schedule space shrank. Otherwise, the contribution of each
   *  reduction could only be obtained by toggling its flag and re-running the
   *  whole verification, which does not scale to a benchmark set (issue #6831,
   *  cause 1). */
  struct reduction_statst
  {
    /** Largest thread count any explored state reached, main included. Also
     *  what decides whether the run is worth reporting on at all. */
    unsigned long peak_threads = 1;
    /** Formulas handed to the caller, one per schedule.
     *
     *  This includes schedules cut short: get_next_formula still returns a
     *  formula for the prefix when MPOR or a hash collision prunes it. Under
     *  DFS the complete schedules are therefore `schedules_explored -
     *  pruned_by_mpor - pruned_by_hash`. Compare that figure across
     *  configurations, not this one, which can make an effective reduction look
     *  like a bigger search (issue #6831, #6953).
     */
    unsigned long schedules_explored = 0;
    /** pruned_by_mpor, pruned_by_hash and pruned_by_cs_bound share a unit:
     *  context-switch points at which that reduction stopped the search from
     *  branching further. */
    unsigned long pruned_by_mpor = 0;
    unsigned long pruned_by_hash = 0;
    /** Switch targets a sleep set removed. Not the same unit as the others:
     *  each node decides its next thread twice (get_next_formula and again
     *  via step_next_state on backtracking), so one skip can count twice. It
     *  shows whether and roughly how often sleep sets fired, not a count of
     *  nodes. */
    unsigned long pruned_by_sleep = 0;
    /** Only counts points where a switch was still available, i.e. where the
     *  bound truncated rather than the program simply terminating. */
    unsigned long pruned_by_cs_bound = 0;

    bool is_concurrent() const
    {
      return peak_threads > 1;
    }
  };
  reduction_statst reduction_stats;

  /** Log the reduction counters. Silent on a single-threaded run, which has
   *  no schedule space to report on. */
  void report_reduction_stats() const;

  /**
   *  Record that the subtree below the frame being explored was cut short --
   *  by the context bound, by MPOR, by a state-hash collision, by an unwind
   *  bound truncating a loop, by a switch that drops parked paths, or by
   *  __ESBMC_switch_away_from -- rather than exhausted. Sleep sets are sound
   *  only over an exhausted subtree:
   *  skipping thread t at a node claims an already-explored schedule covers
   *  the interleaving, which a truncated search may never have produced. The
   *  two orders also differ in cost, so under --context-bound the covering
   *  schedule can need one context switch more than the budget allows.
   *
   *  Two cuts are deliberately not recorded, as doing so would make sleep sets
   *  inert rather than merely weaker:
   *   - An unviable interleaving. See get_next_formula for why it loses no
   *     coverage; the argument is about the active thread's guard, not the
   *     whole state's.
   *   - check_if_ileaves_blocked's main-thread-ended rule. It fires on a
   *     property of the state rather than of the search order (#4584), so it
   *     cuts every branch alike: past that node no switch is honoured, each
   *     surviving thread runs as one transition, and a recorded footprint
   *     covers that thread's whole remaining access set -- coarse enough that a
   *     conflicting thread wakes.
   */
  void mark_search_truncated();

protected:
  struct scheduler_framet
  {
    std::vector<bool> explored_threads;
    /** Sleep set (--sleep-sets): threads whose exploration from this node would
     *  revisit an equivalent interleaving, each mapped to the footprint of the
     *  transition it took when it was put to sleep -- which is the transition
     *  it would take from here, for as long as it stays asleep. Empty unless
     *  the flag is on. */
    std::map<unsigned int, execution_statet::transition_footprintt> sleeping;

    void ensure_thread_count(unsigned int count);
    void reset(unsigned int count);
    void mark_all_explored(unsigned int count);
    bool is_explored(unsigned int tid) const;
    void mark_explored(unsigned int tid);
    bool is_sleeping(unsigned int tid) const;
  };

  struct exploration_framet
  {
    std::shared_ptr<execution_statet> state;
    scheduler_framet scheduler;
    /** Thread whose switch created this frame; on backtracking it goes into
     *  the parent's sleep set. UINT_MAX for the root. */
    unsigned int entered_via = UINT_MAX;
    /** Whether everything below this frame was actually explored. Cleared by
     *  any reduction that cut the subtree short, and propagated to the parent
     *  on backtracking. A sleep set may only record a thread whose subtree was
     *  exhausted -- see mark_search_truncated. */
    bool exhaustive = true;
  };

  scheduler_framet &get_cur_scheduler_frame();
  const scheduler_framet &get_cur_scheduler_frame() const;

  /** Wake any sleeping thread the transition just taken is dependent on, and
   *  mark the search truncated if a switch would now drop parked paths.
   *  A no-op unless --sleep-sets is set. */
  void update_sleep_set();

  bool dfs_explore_thread(unsigned int tid);
  void erase_current_frame();

  /** Erase fully-explored frames from the top of exploration_frames until
   *  step_next_state takes an unexplored switch or the stack empties. In the
   *  former case, cur_frame_it then points at the newly pushed top frame. */
  void drain_to_unexplored();

  /** Stack of exploration frames representing the current interleaving.
   *  Each frame owns one execution state plus the scheduler bookkeeping for the
   *  switches out of it. The stack starts with a single frame containing the
   *  "main" state, and is empty once exploration ends.
   *  @see print_ileave_trace
   */
  std::list<exploration_framet> exploration_frames;
  /** Iterator recording the exploration frame we're operating on. */
  std::list<exploration_framet>::iterator cur_frame_it;
  /** Target from which all targets are cloned, so that exploration need not
   *  know its concrete class. */
  std::shared_ptr<symex_targett> target_template;
  /** Limit on context switches; -1 for no limit */
  int CS_bound;
  /** Timeslice limit read from the "time-slice" option; currently unused. */
  int TS_slice;
  /** Next thread ID to switch to, as decide_ileave_direction chose. */
  unsigned int next_thread_id;
  /** Whether partial-order-reduction is enabled */
  bool por;
  /** Whether sleep sets prune the search (--sleep-sets). */
  bool sleep_sets;
  /** State hashes discovered, mapped to the smallest context-switch count at
   *  which each was seen. A collision prunes only when the recorded cswitch is
   *  no greater than the current state's; pruning a state with more remaining
   *  budget would be unsound under --context-bound. */
  std::unordered_map<std::size_t, int> hit_hashes;
  /** --interactive-ileaves: the user picks the interleaving directions. */
  bool interactive_ileaves;
  /** Are we using the --smt-during-symex method? */
  bool smt_during_symex;

  /** For each accessed object, the IDs of the threads that accessed it in any
   *  interleaving explored so far. */
  std::unordered_map<expr2tc, std::list<unsigned int>, irep2_hash> vars_map;
  /** The accessed objects that record_access_key has treated as global, in any
   *  interleaving. */
  std::unordered_set<expr2tc, irep2_hash> is_global;

  /** Static over-approximation of globals that may be written anywhere in
   *  the program. Populated once at construction by scan_program_writes().
   *  Used to skip context switches on variables that are only read across
   *  all threads. */
  std::unordered_set<irep_idt, irep_id_hash> ever_written_globals;

  /** Globals a write through a pointer may change: those whose address is
   *  taken anywhere in the program (including the global initialisers in
   *  __ESBMC_main), less const objects. ESBMC normalises every array/function
   *  decay into an explicit address_of, so a global that never appears under
   *  an address_of can never enter any pointer's value set. */
  std::unordered_set<irep_idt, irep_id_hash> pointer_writable_globals;

  /** Non-static locals whose address is taken anywhere. The pointer may reach
   *  another thread, so MPOR keys their accesses as it does a global's. */
  std::unordered_set<irep_idt, irep_id_hash> address_taken_locals;

  /** Set when the static scan sees a write through a pointer it cannot
   *  resolve. Such a write can only land on a global whose address escaped, so
   *  may_be_written() combines this flag with pointer_writable_globals. */
  bool any_indirect_write = false;

  /** --cswitch-skip-readonly-globals: skip context switches on reads of globals
   *  that are never written. */
  bool readonly_global_opt = false;

  /** Walk all goto instructions once and collect the names of every global
   *  that may be written. */
  void scan_program_writes();

  /** Fill pointer_writable_globals and address_taken_locals from every body. */
  void scan_address_taken();

public:
  /** Static or heap storage: shared however it is reached. */
  static bool has_shared_lifetime(const symbolt &s)
  {
    return s.static_lifetime || s.get_type().is_dynamic_set();
  }

  /** The struct objects --field-sensitive-ssa splits into fields. */
  split_structst split_structs;

  bool is_address_taken_local(const irep_idt &name) const
  {
    return address_taken_locals.count(name) != 0;
  }

  /** Static or heap storage, or a local whose address may reach a thread. */
  bool is_shared_storage(const symbolt &s) const
  {
    return has_shared_lifetime(s) || address_taken_locals.count(s.id) != 0;
  }

  /** True if `name` may be written by some thread somewhere in the program.
   *  Conservatively returns true when the optimisation is disabled. */
  bool may_be_written(const irep_idt &name) const
  {
    if (!readonly_global_opt || address_taken_locals.count(name) != 0)
      return true;
    // A direct, named write somewhere in the program.
    if (ever_written_globals.count(name) != 0)
      return true;
    // A write through an unresolved pointer can only target a global whose
    // address has escaped; a never-address-taken global stays read-only.
    return any_indirect_write && pointer_writable_globals.count(name) != 0;
  }

protected:
  friend class execution_statet;
  friend void build_goto_symex_classes();
};

#endif /* REACHABILITY_TREE_H_ */
