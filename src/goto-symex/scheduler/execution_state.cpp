#include <goto-programs/partial_order_scope.h>
#include <goto-symex/equation/symex_target_equation.h>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <goto-symex/symex_invariant.h>
#include <langapi/language_ui.h>
#include <langapi/languages.h>
#include <langapi/mode.h>
#include <cerrno>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <util/base/breakpoint.h>
#include <util/base/filesystem.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>
#include <util/expr/type_byte_size.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>
#include <util/symtab/pretty.h>
#include <vector>
#include <util/base/yaml_parser.h>

thread_local unsigned int execution_statet::node_count = 0;
thread_local unsigned int execution_statet::dynamic_counter = 0;

execution_statet::execution_statet(
  const goto_functionst &goto_functions,
  const namespacet &ns,
  reachability_treet *art,
  std::shared_ptr<symex_targett> _target,
  contextt &context,
  std::shared_ptr<ex_state_level2t> l2init,
  optionst &options)
  : goto_symext(ns, context, goto_functions, std::move(_target), options),
    state_level2(std::move(l2init)),
    global_value_set(ns)
{
  art1 = art;
  CS_number = 0;
  node_id = 0;
  tid_is_set = false;
  monitor_tid = 0;
  mon_from_tid = false;
  monitor_from_tid = 0;
  guard_execution = guard_execution_name;
  if (options.get_bool_option("schedule"))
    interleaving_guard = get_guard_identifier();
  interleaving_unviable = false;
  main_returned = false;
  symex_trace = options.get_bool_option("symex-trace");
  smt_during_symex = options.get_bool_option("smt-during-symex");
  smt_thread_guard = options.get_bool_option("smt-thread-guard");
  no_propagation = options.get_bool_option("no-propagation");
  partial_order = options.get_bool_option("partial-order");
  if (partial_order)
  {
    shared_locals = partial_order_shared_locals(goto_functions, ns);
    constant_globals = partial_order_constant_globals(goto_functions, ns);
    cancels = partial_order_calls(goto_functions, "pthread_cancel");
    detaches = partial_order_calls(goto_functions, "pthread_detach");
  }

  goto_functionst::function_mapt::const_iterator it =
    goto_functions.function_map.find("__ESBMC_main");
  if (it == goto_functions.function_map.end())
  {
    log_error("main symbol not found; please set an entry point");
    abort();
  }

  const goto_programt *goto_program = &(it->second.body);

  // Initialize initial thread state
  goto_symex_statet state(
    *state_level2, global_value_set, ns, no_propagation, art->split_structs);
  state.initialize(
    (*goto_program).instructions.begin(),
    (*goto_program).instructions.end(),
    goto_program,
    0);

  if (validate_witness)
  {
    const std::string &witness_path = options.get_option("witness");
    if (!witness_path.empty())
    {
      const auto &wps = yaml_parser::get_waypoints(witness_path);
      if (!wps.empty())
      {
        state.witness_segs.resize(wps.back().segment_idx + 1);
        for (const auto &wp : wps)
        {
          state.witness_segs[wp.segment_idx].push_back(wp);
          auto &segments = state.witness_locations[{wp.type, wp.line_id}];
          if (segments.empty() || segments.back() != wp.segment_idx)
            segments.push_back(wp.segment_idx);
        }
      }
    }
  }

  threads_state.push_back(state);
  preserved_paths.emplace_back();
  cur_state = &threads_state.front();
  cur_state->global_guard.make_true();
  cur_state->global_guard.add(get_guard_identifier());

  atomic_numbers.push_back(0);

  thread_start_data.emplace_back();

  // Initial mpor tracking.
  thread_last_reads.emplace_back();
  thread_last_writes.emplace_back();
  // One thread with one dependency relation.
  dependency_chain.emplace_back();
  dependency_chain.back().push_back(0);
  thread_last_transition.push_back(0);
  transition_ordinal = 0;
  mpor_says_no = false;

  cswitch_forced = false;
  active_thread = 0;
  last_active_thread = 0;
  node_count = 0;
  nondet_count = 0;

  thread_cswitch_threshold = (options.get_bool_option("ltl")) ? 3 : 2;
  // Ordinary SSA storage lets replay progress follow deferred-path merges.
  if (validate_witness)
    witness_cursor = materialise_old_snapshot(
      constant_int2tc(get_uint64_type(), 0), guard2tc());
}

execution_statet::execution_statet(const execution_statet &ex)
  : goto_symext(ex),
    state_level2(
      std::dynamic_pointer_cast<ex_state_level2t>(ex.state_level2->clone())),
    global_value_set(ex.global_value_set)
{
  // The base slice is already copied by goto_symext(ex) in the
  // initialiser list; state_level2 / global_value_set are cloned there
  // too. copy_derived_from populates execution_statet's own fields
  // without touching the base, state_level2, threads_state, or
  // global_value_set.
  copy_derived_from(ex);

  // Regenerate threads state using the cloned level2/value_set so each
  // goto_symex_statet refers to the new instance, not the source's.
  threads_state.clear();
  for (const auto &t : ex.threads_state)
    threads_state.emplace_back(t, *state_level2, global_value_set);

  // Reassign which state is currently being worked on.
  cur_state = &threads_state[active_thread];
}

void execution_statet::copy_derived_from(const execution_statet &ex)
{
  // Only execution_statet's own scheduling fields are touched here. The
  // goto_symext base, state_level2, threads_state, and global_value_set
  // are deliberately omitted: the copy constructor handles them via its
  // initialiser list (base + state_level2 clone + global_value_set) and
  // body (threads_state rebuilt against the cloned level2).

  preserved_paths = ex.preserved_paths;
  atomic_numbers = ex.atomic_numbers;
  thread_start_data = ex.thread_start_data;
  last_active_thread = ex.last_active_thread;
  last_transition = ex.last_transition;
  active_thread = ex.active_thread;
  guard_execution = ex.guard_execution;
  nondet_count = ex.nondet_count;
  node_id = ex.node_id;
  interleaving_guard = ex.interleaving_guard;
  interleaving_unviable = ex.interleaving_unviable;
  main_returned = ex.main_returned;

  monitor_tid = ex.monitor_tid;
  tid_is_set = ex.tid_is_set;
  monitor_from_tid = ex.monitor_from_tid;
  mon_from_tid = ex.mon_from_tid;
  thread_cswitch_threshold = ex.thread_cswitch_threshold;
  symex_trace = ex.symex_trace;
  smt_during_symex = ex.smt_during_symex;
  smt_thread_guard = ex.smt_thread_guard;
  no_propagation = ex.no_propagation;
  partial_order = ex.partial_order;
  shared_locals = ex.shared_locals;
  constant_globals = ex.constant_globals;
  lock_waits = ex.lock_waits;
  try_locks = ex.try_locks;
  named_values = ex.named_values;
  held_claims = ex.held_claims;
  lock_depths = ex.lock_depths;

  CS_number = ex.CS_number;

  thread_last_reads = ex.thread_last_reads;
  thread_last_writes = ex.thread_last_writes;
  dependency_chain = ex.dependency_chain;
  thread_last_transition = ex.thread_last_transition;
  transition_ordinal = ex.transition_ordinal;
  mpor_says_no = ex.mpor_says_no;
  cswitch_forced = ex.cswitch_forced;

  state_level2->owner = this;
}

/* Mutex / condition-var / rwlock / barrier / spinlock types, looking through
 * arrays: `pthread_mutex_t m[N]` collects as the array symbol, whose type is
 * an array rather than the struct (#6480). */
static bool is_pthread_sync_type(type2tc t)
{
  while (is_array_type(t))
    t = to_array_type(t).subtype;
  if (is_nil_type(t))
    return false;
  if (is_struct_type(t))
  {
    const std::string &n = to_struct_type(t).name.as_string();
    return n.find("pthread_mutex_t") != std::string::npos ||
           n.find("pthread_cond_t") != std::string::npos ||
           n.find("pthread_rwlock_t") != std::string::npos ||
           n.find("pthread_barrier_t") != std::string::npos ||
           n.find("pthread_spinlock_t") != std::string::npos;
  }
  if (is_union_type(t))
  {
    const std::string &n = to_union_type(t).name.as_string();
    return n.find("pthread_mutex_t") != std::string::npos ||
           n.find("pthread_cond_t") != std::string::npos ||
           n.find("pthread_rwlock_t") != std::string::npos;
  }

  return false;
}

/* Build the MPOR key for element `elem` of a lock array. Both the pointer
 * path (which knows a byte offset) and a direct `m[i]` access (which knows an
 * element index) funnel through here so the two produce the same key. */
static expr2tc mpor_lock_array_key(const expr2tc &array, const BigInt &elem)
{
  const type2tc &subtype = to_array_type(array->type).subtype;
  return index2tc(subtype, array, constant_int2tc(index_type2(), elem));
}

/* Is `e` an array of pthread sync objects that we key per element? */
static bool is_lock_array(const expr2tc &e)
{
  return is_array_type(e->type) && is_pthread_sync_type(e->type);
}

/* Two MPOR keys conflict when they may name the same storage. A refined
 * lock-array key (index2t over the array symbol, see get_expr_globals) and the
 * whole-array key for that same symbol may name the same element, so they must
 * be treated as conflicting; two refined keys for distinct elements may not. */
static bool mpor_keys_may_alias(const expr2tc &a, const expr2tc &b)
{
  if (a == b)
    return true;
  if (is_index2t(a) == is_index2t(b))
    return false;
  const expr2tc &base_a = is_index2t(a) ? to_index2t(a).source_value : a;
  const expr2tc &base_b = is_index2t(b) ? to_index2t(b).source_value : b;
  return base_a == base_b;
}

static bool mpor_set_conflicts(const std::set<expr2tc> &s, const expr2tc &key)
{
  for (const expr2tc &e : s)
    if (mpor_keys_may_alias(e, key))
      return true;
  return false;
}

/// Whether __ESBMC_main has exit-time code (atexit handlers, static
/// destructors) to run between main's return at \p call and the end hook.
static bool exit_code_follows(goto_programt::const_targett call)
{
  const goto_programt::instructiont &next = *std::next(call);
  if (next.function != "__ESBMC_main" || !next.is_function_call())
    return false;
  const expr2tc &function = to_code_function_call2t(next.code).function;
  return !is_symbol2t(function) ||
         to_symbol2t(function).thename != "c:@F@__ESBMC_pthread_end_main_hook";
}

void execution_statet::symex_end_function(
  reachability_treet &art,
  const goto_programt::instructiont &instruction)
{
  const bool main_ends = (instruction.function == "c:@F@main" ||
                          instruction.function == "c:@F@main#") &&
                         !options.get_bool_option("memory-leak-check") &&
                         !options.get_bool_option("termination");

  if (instruction.function == "__ESBMC_main")
    end_thread();
  else if (
    main_ends &&
    exit_code_follows(get_active_state().top().calling_location.pc))
  {
    // Returning from main is a call to exit() (C11 5.1.2.2.3), which runs
    // the atexit functions and, in C++, destroys objects with static
    // storage duration ([basic.start.term]) before the process ends.
    // __ESBMC_main does both before __ESBMC_pthread_end_main_hook; run them
    // atomically and end the path when that hook returns.
    main_returned = true;
    increment_active_atomic_number();
    goto_symext::symex_step(art);
  }
  else if (
    main_ends || (main_returned &&
                  instruction.function == "c:@F@__ESBMC_pthread_end_main_hook"))
  {
    // End the main thread to avoid exploring further interleavings.
    // TODO: we should support verifying memory leaks in multi-threaded C
    // programs.
    //
    // Returning from main is a call to exit(): the process terminates and
    // every other thread is torn down (C11 5.1.2.2.3), so a thread still
    // waiting on a lock main held is not deadlocked. This point is reached
    // only after a real return -- pthread_exit() ends in
    // __ESBMC_assume(0) -- so a program whose threads outlive main via
    // pthread_exit keeps being explored under --deadlock-check (#6479).
    //
    // Skipped under --termination: the strategy inserts an
    // `assert(false)` after the main() call in __ESBMC_main to
    // detect terminating paths. The assume(false) here would kill
    // the path before reaching that marker; the assertion would
    // never become a VCC.
    // Under --partial-order the spawned threads run after main in the
    // equation, so an assume(false) here would make their claims vacuous.
    if (!partial_order)
      assume(gen_false_expr());
    end_thread();
    interleaving_unviable = true;
  }
  else
  {
    // Fall through to base class
    goto_symext::symex_step(art);
  }
}

void execution_statet::symex_step(reachability_treet &art)
{
  statet &state = get_active_state();
  const goto_programt::instructiont &instruction = *state.source.pc;
  last_transition = transition_resultt();
  last_transition.thread_id = active_thread;

  merge_gotos();

  // If current state guard is false, it shouldn't perform further context
  // switch.
  if (
    !state.guard.is_false() || !is_cur_state_guard_false(state.guard.as_expr()))
    interleaving_unviable = false;
  else
    interleaving_unviable = true;

  // Don't convert if it's a inductive instruction and we are running the base
  // case or forward condition
  if (
    (base_case || forward_condition) && instruction.inductive_step_instruction)
  {
    // This assertion will prevent us of having weird side-effects (issue #538)
    // e.g. having inductive step instructions in a incremental strategy.
    // --termination also legitimately produces inductive-step instructions
    // (the post-main assert(false) marker inserted by goto_termination).
    assert(
      (k_induction || options.get_bool_option("termination")) &&
      "Inductive step instructions should be set only for k-induction "
      "or termination");
    cur_state->source.pc++;
    return;
  }

  if (options.get_bool_option("show-symex-value-sets"))
  {
    log_status("");
    state.value_set.dump();
  }

  if (symex_trace || options.get_bool_option("show-symex-value-sets"))
  {
    std::ostringstream oss;
    state.source.pc->output_instruction(ns, "", oss, false);
    log_result("{}", oss.str());
  }

  // We use this to break when we are about to run an instruction through symex
  if (break_insn != 0 && break_insn == instruction.location_number)
    breakpoint();

  record_shared_reads(instruction);

  switch (instruction.type)
  {
  case END_FUNCTION:
    record_frame_ends(instruction.function);
    symex_end_function(art, instruction);
    break;
  case ATOMIC_BEGIN:
    record_atomic_event(symex_targett::ATOMIC_BEGIN, instruction);
    state.source.pc++;
    increment_active_atomic_number();
    break;
  case ATOMIC_END:
    decrement_active_atomic_number();
    record_atomic_event(symex_targett::ATOMIC_END, instruction);
    state.source.pc++;
    break;
  case FUNCTION_CALL:
    symex_call(art, instruction);
    break;
  case DEAD:
    record_local_lifetime(to_code_dead2t(instruction.code).value, false);
    goto_symext::symex_step(art);
    break;
  case RETURN:
    symex_return_instruction(instruction);
    break;
  default:
    goto_symext::symex_step(art);
  }
}

void execution_statet::symex_return_instruction(
  const goto_programt::instructiont &instruction)
{
  statet &state = get_active_state();
  if (
    !state.guard.is_false() || !is_cur_state_guard_false(state.guard.as_expr()))
  {
    expr2tc thecode = instruction.code, assign;
    if (make_return_assignment(assign, thecode))
    {
      auto saved_source = cur_state->source;
      cur_state->source = cur_state->top().calling_location;
      if (!partial_order)
        goto_symext::symex_assign(assign);
      else if (!partial_order_update(assign, false, guard2tc()))
      {
        goto_symext::symex_assign(assign);
        collect_pointer_targets(to_code_assign2t(assign).target);
      }
      cur_state->source = saved_source;
    }
    // symex_return falsifies the path guard, and analyze_assign ignores a
    // false guard, so a shared write performed by the return assignment
    // offers no context-switch point unless analyzed first. The guard a
    // switch here must chain is likewise the one from before the return
    // (issue #6558).
    analyze_assign(assign);
    last_transition.parent_guard = threads_state[active_thread].guard;
    symex_return(thecode);
  }
  state.source.pc++;
}

void execution_statet::symex_assign(
  const expr2tc &code,
  const bool hidden,
  const guard2tc &guard)
{
  if (partial_order && partial_order_update(code, hidden, guard))
    return;

  const size_t allocated = dynamic_memory.size();
  goto_symext::symex_assign(code, hidden, guard);

  if (partial_order)
  {
    record_allocations(allocated);
    collect_pointer_targets(to_code_assign2t(code).target);
  }
  if (partial_order || threads_state.size() >= thread_cswitch_threshold)
    analyze_assign(code);
}

void execution_statet::claim(
  const expr2tc &expr,
  const std::string &msg,
  bool user_assertion)
{
  goto_symext::claim(expr, msg, user_assertion);

  if (threads_state.size() >= thread_cswitch_threshold)
    analyze_read(expr);
}

void execution_statet::symex_goto(const expr2tc &old_guard)
{
  last_transition.parent_guard = threads_state[active_thread].guard;

  // Analyze the guard's shared reads before executing the goto: a
  // constant-true guard kills the fall-through path guard, and analyzing
  // afterwards would then skip the read entirely, losing the context-switch
  // point at the branch (issue #6558).
  if (threads_state.size() >= thread_cswitch_threshold)
    analyze_read(old_guard);

  goto_symext::symex_goto(old_guard);
}

void execution_statet::record_parked_path(
  goto_programt::const_targett target,
  statet::merge_state_listt::iterator parked)
{
  last_transition.parked = parked_patht{target, parked};
}

void execution_statet::assume(const expr2tc &assumption)
{
  goto_symext::assume(assumption);

  if (threads_state.size() >= thread_cswitch_threshold)
    analyze_read(assumption);
}

void execution_statet::defer_assumption(const expr2tc &assumption)
{
  goto_symext::defer_assumption(assumption);

  if (threads_state.size() >= thread_cswitch_threshold)
    analyze_read(assumption);
}

void execution_statet::symex_printf(const expr2tc &lhs, expr2tc &code)
{
  // A shared global passed to printf is read here and nowhere else, so without
  // this the read is missing from thread_last_reads and every reduction that
  // consults it treats the transition as independent of a writer (issue #6831).
  if (threads_state.size() >= thread_cswitch_threshold)
    analyze_read(code);

  goto_symext::symex_printf(lhs, code);
}

void execution_statet::note_bounded_loop_truncation()
{
  goto_symext::note_bounded_loop_truncation();
  art1->mark_search_truncated();
}

void execution_statet::reset_dynamic_counter(unsigned value)
{
  dynamic_counter = value;
}

unsigned int &execution_statet::get_dynamic_counter()
{
  return dynamic_counter;
}

unsigned int &execution_statet::get_nondet_counter()
{
  return nondet_count;
}

goto_symex_statet &execution_statet::get_active_state()
{
  return threads_state.at(active_thread);
}

const goto_symex_statet &execution_statet::get_active_state() const
{
  return threads_state.at(active_thread);
}

unsigned int execution_statet::get_active_atomic_number() const
{
  return atomic_numbers.at(active_thread);
}

void execution_statet::increment_active_atomic_number()
{
  atomic_numbers.at(active_thread)++;
}

void execution_statet::decrement_active_atomic_number()
{
  atomic_numbers.at(active_thread)--;
}

expr2tc execution_statet::get_guard_identifier()
{
  return symbol2tc(
    get_bool_type(),
    guard_execution,
    symbol_renaming_level::level1,
    CS_number,
    0,
    node_id,
    0);
}

void execution_statet::switch_to_thread(unsigned int i)
{
  last_active_thread = active_thread;
  active_thread = i;
  cur_state = &threads_state[active_thread];
}

bool execution_statet::check_if_ileaves_blocked()
{
  if (art1->get_CS_bound() != -1 && CS_number >= art1->get_CS_bound())
  {
    // Only count this as truncation if a switch was actually available;
    // otherwise every terminal state would look truncated.
    for (unsigned int i = 0; i < threads_state.size(); ++i)
      if (
        i != active_thread && !threads_state[i].thread_ended &&
        !threads_state[i].call_stack.empty())
      {
        art1->cs_bound_pruned = true;
        ++art1->reduction_stats.pruned_by_cs_bound;
        art1->mark_search_truncated();
        break;
      }
    return true;
  }

  if (get_active_atomic_number() > 0)
    return true;

  // A directed monitor step runs from switch_to_monitor to its paired switch
  // away. The caller's ATOMIC_BEGIN does not cover it -- atomic counts are
  // per-thread and the monitor's own is zero -- so interleaving here would
  // abandon the monitor mid-step and strand the bookkeeping (#6585). The
  // instrumented sites in property_monitors.cpp are all atomic anyway; the one
  // exception is libltl2ba's own switch in ltl2ba_start_monitor, which runs
  // before any user thread exists.
  if (mon_from_tid)
    return true;

  if (art1->directed_interleavings)
    // Don't generate interleavings automatically - instead, the user will
    // inserts intrinsics identifying where they want interleavings to occur,
    // and to what thread.
    return true;

  // Don't generate further interleavings since the __ESBMC_main thread has
  // ended. Whether it has is a property of *this* state, not of the search:
  // the reachability tree's own flag is set once and never cleared on
  // backtracking, so a single branch running main to completion used to
  // disable interleaving for every branch explored afterwards -- which is
  // where the racy schedules live (#4584).
  if (
    !threads_state.empty() && threads_state[0].thread_ended &&
    !options.get_bool_option("deadlock-check") &&
    !options.get_bool_option("data-races-check"))
    return true;

  // The monitor never counts: it is stepped by directed switches, so it does
  // not make an otherwise single-threaded program worth interleaving (#6585).
  if (threads_state.size() < 2u + (tid_is_set ? 1u : 0u))
    return true;

  return false;
}

bool execution_statet::all_threads_terminal() const
{
  for (const auto &ts : threads_state)
    if (!ts.thread_ended && !ts.call_stack.empty())
      return false;
  return true;
}

void execution_statet::end_thread()
{
  get_active_state().thread_ended = true;
  // If ending in an atomic block, the switcher fails to switch to another
  // live thread (because it's trying to be atomic). So, disable atomic blocks
  // when the thread ends.
  atomic_numbers[active_thread] = 0;

  // A monitor that runs out of prefix bound ends mid-step, so its paired
  // switch away never clears the in-flight flag. Left set it would block
  // every later interleaving, the same way a stale atomic count would.
  if (tid_is_set && active_thread == monitor_tid)
    mon_from_tid = false;
}

void execution_statet::update_after_switch_point()
{
  execute_guard();

  // MPOR records the variables accessed in last transition taken; we're
  // starting a new transition, so for the current thread, clear records.
  thread_last_reads[active_thread].clear();
  thread_last_writes[active_thread].clear();

  cswitch_forced = false;

  // If we've context switched, then wipe out all symbolic paths in the source
  // thread that didn't context switch, otherwise they'll observe other thread
  // PCs advancing with no change in state. However if we've hit a context
  // switch point and _not_ switched, don't wipe those symbolic paths, they
  // need to be preserved in at least one interleaving.
  if (last_active_thread != active_thread)
  {
    preserve_last_paths(last_transition);
    cull_all_paths();
    restore_last_paths();
  }
}

void execution_statet::preserve_last_paths(const transition_resultt &transition)
{
  // If the thread terminated, there are no paths to preserve: this is the final
  // switching away.
  if (threads_state[last_active_thread].thread_ended)
    return;

  // Examine the current execution state and the explicit result of the last
  // transition, deciding which paths are going to be preserved after this
  // context switch. The current instruction and guard are guaranteed (unless
  // the guard is false), and any branch path generated by the transition has
  // already been recorded by the GOTO symex step.

  auto &pp = preserved_paths[last_active_thread];
  auto &ls = threads_state[last_active_thread];
  assert(pp.size() == 0 && "Unmerged preserved paths in ex_state");
  assert(
    transition.thread_id == last_active_thread &&
    "Preserving paths for the wrong transition thread");

  // Add the current path to the set of paths to be preserved. Don't do this
  // if the current guard is false, though.
  if (!ls.guard.is_false() || !is_cur_state_guard_false(ls.guard.as_expr()))
    pp.push_back(std::make_pair(ls.source.pc, merge_statet(ls)));

  if (transition.parked)
  {
    // The GOTO or RETURN that produced this transition pushed a merge_statet
    // onto ls.top().merge_state_map[transition.parked->target]. We captured
    // an iterator to it at the time, so no further scan or guard matching
    // is needed.
    //
    // Sanity: the map entry for the recorded target must still exist.
    // See parked_patht::snapshot docs for why the iterator can survive
    // the clone but stays load-bearing: this assertion does NOT catch
    // a dangling iterator, only the easier case where the list entry
    // itself disappeared.
    assert(
      ls.top().merge_state_map.count(transition.parked->target) &&
      "parked path target missing from merge_state_map");
    pp.emplace_back(
      transition.parked->target, merge_statet(*transition.parked->snapshot));
  }

  // We must have picked up at least one path to merge
  if (pp.size() == 0)
  {
    // Even better: if the guard is now false, and we're context switching away,
    // then something like assume(0) occurred: no paths can continue in this
    // thread from this point. And anything we context switch to will get a
    // false guard too and thus expire.
    // Ideally at this point we would bail and return our formula to the RT
    // class, but that code is way too fragile. Instead, continue with an ended
    // thread that infects all other threads with it's false guard until we
    // complete.
    // We can't tell the assume(0) case apart from an internal logic bug that
    // also produced an empty preserved-paths list. Log so traces are
    // greppable; the normal path is a legitimate assume(0).
    log_debug(
      "symex",
      "preserve_last_paths: no paths preserved for thread {}, ending it "
      "(usually assume(0); investigate if you don't expect one here)",
      last_active_thread);
    threads_state[last_active_thread].thread_ended = true;
    atomic_numbers[last_active_thread] = 0;
  }
}

void execution_statet::cull_all_paths()
{
  // A false guard means this thread's live continuations are its parked
  // merge states. If the switch-out preserved nothing, keep them (GitHub
  // issue #608). When paths were preserved, fall through and clear:
  // restore_last_paths re-parks them against the present level2 values, and
  // the stale twins left behind here would otherwise resurrect pre-switch
  // values at the merge, losing every write other threads made since the
  // branch (issue #6558).
  if (
    (is_false(cur_state->guard.as_expr()) ||
     is_cur_state_guard_false(cur_state->guard.as_expr())) &&
    preserved_paths[active_thread].empty())
    return;

  // Walk through _all_ symbolic paths in the program and wipe them out.
  // Current path is easy: set the guard to false. phi_function will overwrite
  // any different valuation left in the l2 map.
  cur_state->guard.make_false();

  // This completely removes all symbolic paths that were going to be merged
  // back in at some point in the future.
  for (auto &frame : cur_state->call_stack)
  {
    frame.merge_state_map.clear();
  }
}

void execution_statet::restore_last_paths()
{
  // For each preserved path: create a fresh new merge_statet with data values
  // created from the present values of l2-renaming and value set, as we
  // (presumably) switch back in from a different thread. Then schedule the
  // states to be merged in at their original locations.
  // Given that we're discarding a lot of data here this could all be more
  // efficient, but it's what we've got.

  auto &list = preserved_paths[active_thread];
  for (auto const &p : list)
  {
    const auto &loc = p.first;
    const auto &gs = p.second;

    // This is an experimental option to stop the verification process
    // if we have more than one state at a given location to merge.
    if (
      options.get_bool_option("no-goto-merge") &&
      cur_state->top().merge_state_map[loc].size() != 0)
    {
      log_error(
        "There are goto statements that shouldn't be merged at this point");
      abort();
    }
    // Create a fresh new merge_statet to be merged in at the target insn.
    // Capture the inserted element directly: if the list already has older
    // entries at this location (a different preserved path joining at the
    // same instruction), reading .begin() would alias the wrong entry and
    // corrupt it via the writes below.
    auto &new_gs =
      cur_state->top().merge_state_map[loc].emplace_back(*cur_state);

    // Proceed to fill new_gs with old data. Ideally this would be a method...
    new_gs.num_instructions = gs.num_instructions;
    new_gs.guard = gs.guard;
    assert(new_gs.thread_id == gs.thread_id);
  }

  list.clear();
}

bool execution_statet::is_cur_state_guard_false(const expr2tc &guard)
{
  // So, can the assumption actually be true? If enabled, ask the solver.
  if (smt_thread_guard)
  {
    expr2tc parent_guard = guard;

    runtime_encoded_equationt *rte =
      dynamic_cast<runtime_encoded_equationt *>(target.get());

    expr2tc the_question = equality2tc(gen_true_expr(), parent_guard);

    try
    {
      tvt res = rte->ask_solver_question(the_question);
      if (res.is_false())
        return true;
    }
    catch (runtime_encoded_equationt::dual_unsat_exception &e)
    {
      // Basically, this means our _assumptions_ here are false as well, so
      // neither true or false guards are possible. Consider this as meaning
      // that the guard is false.
      return true;
    }
  }

  return is_false(guard);
}

void execution_statet::execute_guard()
{
  node_id = node_count++;
  expr2tc guard_expr = get_guard_identifier();
  expr2tc parent_guard;
  const expr2tc parent_node = interleaving_guard;
  if (parent_node)
    interleaving_guard = guard_expr;

  // Preserve the existing false-guard handling for context switches taken
  // immediately after a branch, but keep the branch parent state explicit.
  if (last_transition.parent_guard && last_transition.parent_guard->is_false())
  {
    guard2tc tmp = *last_transition.parent_guard;
    tmp |= threads_state[last_active_thread].guard;
    parent_guard = tmp.as_expr();
  }
  else if (last_transition.parked && last_transition.parent_guard)
  {
    // Switching right after a step that parked the thread's continuation:
    // chain the guard from before it was parked, since the present one is
    // false. Using it poisons the suffix with assume(false) -- when a
    // constant-true goto killed the fall-through, and at every return, where
    // symex_return always falsifies the guard (issue #6558).
    parent_guard = last_transition.parent_guard->as_expr();
  }
  else
  {
    parent_guard = threads_state[last_active_thread].guard.as_expr();
  }

  // If we simplified the global guard expr to false, write that to thread
  // guards, not the symbolic guard name. This is the only way to bail out of
  // evaluating a particular interleaving early right now.
  if (is_false(parent_guard) || is_cur_state_guard_false(parent_guard))
  {
    // A context switch happens, add last thread state guard to assumption.
    // Under --schedule the node is made unselectable instead.
    if (parent_node)
    {
      if (active_thread != last_active_thread)
        target->assumption(
          guard2tc().as_expr(),
          not2tc(interleaving_guard),
          get_active_state().source,
          first_loop);
    }
    else if (active_thread != last_active_thread)
    {
      target->assumption(
        guard2tc().as_expr(),
        parent_guard,
        get_active_state().source,
        first_loop);
    }
    cur_state->guard.make_false();
    return;
  }

  // Rename value, allows its use in other renamed exprs
  state_level2->make_assignment(guard_expr, expr2tc(), expr2tc());

  // Truth of this guard implies the parent is true.
  state_level2->rename(parent_guard);
  do_simplify(parent_guard);

  if (parent_node)
  {
    // A selected node selects its parent, and implies the path to its switch.
    target->assumption(
      guard2tc().as_expr(),
      implies2tc(interleaving_guard, parent_node),
      get_active_state().source,
      first_loop);
    parent_guard = implies2tc(interleaving_guard, parent_guard);
  }

  if (active_thread != last_active_thread)
    target->assumption(
      guard2tc().as_expr(),
      parent_guard,
      get_active_state().source,
      first_loop);
}

void execution_statet::guard_by_interleaving(expr2tc &expr) const
{
  if (interleaving_guard)
    expr = implies2tc(interleaving_guard, expr);
}

unsigned int execution_statet::add_thread(const goto_programt *prog)
{
  goto_symex_statet new_state(
    *state_level2, global_value_set, ns, no_propagation, art1->split_structs);
  new_state.initialize(
    prog->instructions.begin(),
    prog->instructions.end(),
    prog,
    threads_state.size());

  unsigned int thread_nr = threads_state.size();
  new_state.source.thread_nr = thread_nr;
  if (art1->options.get_bool_option("check-vacuity"))
    new_state.spawn_site = cur_state->instance_key();
  new_state.guard = cur_state->guard;
  new_state.global_guard.make_true();
  new_state.global_guard.add(get_guard_identifier());
  new_state.witness_segs = cur_state->witness_segs;
  new_state.witness_locations = cur_state->witness_locations;
  threads_state.push_back(new_state);
  if (threads_state.size() > art1->reduction_stats.peak_threads)
    art1->reduction_stats.peak_threads = threads_state.size();
  preserved_paths.emplace_back();
  atomic_numbers.push_back(0);

  thread_start_data.emplace_back();

  // We invalidated all threads_state refs, so reset cur_state ptr.
  cur_state = &threads_state[active_thread];

  // Update MPOR tracking data with newly initialized thread
  thread_last_reads.emplace_back();
  thread_last_writes.emplace_back();
  // Unfortunately as each thread has a dependency relation with every other
  // thread we have to do a lot of work to initialize a new one. And initially
  // all relations are '0', no transitions yet.
  for (auto &it : dependency_chain)
  {
    it.push_back(0);
  }
  // And the new threads dependencies,
  dependency_chain.emplace_back();
  for (unsigned int i = 0; i < dependency_chain.size(); i++)
    dependency_chain.back().push_back(0);
  thread_last_transition.push_back(0);

  // While we've recorded the new thread as starting in the designated program,
  // it might not run immediately, thus must have it's path preserved:
  preserved_paths[thread_nr].push_back(
    std::make_pair(
      prog->instructions.begin(), merge_statet(threads_state[thread_nr])));

  return threads_state.size() - 1; // thread ID, zero based
}

void execution_statet::analyze_assign(const expr2tc &code)
{
  if (partial_order)
  {
    record_shared_write(code);
    return;
  }

  if (is_nil_expr(code) || get_active_state().guard.is_false())
    return;

  std::set<expr2tc> global_reads, global_writes;
  const code_assign2t &assign = to_code_assign2t(code);
  get_expr_globals(ns, assign.target, global_writes, access_kindt::WRITE);
  get_expr_globals(ns, assign.source, global_reads, access_kindt::READ);

  if (global_reads.size() > 0 || global_writes.size() > 0)
  {
    // Record read/written data
    thread_last_reads[active_thread].insert(
      global_reads.begin(), global_reads.end());
    thread_last_writes[active_thread].insert(
      global_writes.begin(), global_writes.end());
  }
}

void execution_statet::analyze_read(const expr2tc &code)
{
  if (is_nil_expr(code) || get_active_state().guard.is_false())
    return;

  std::set<expr2tc> global_reads;
  get_expr_globals(ns, code, global_reads, access_kindt::READ);

  if (global_reads.size() > 0)
  {
    // Record read data
    thread_last_reads[active_thread].insert(
      global_reads.begin(), global_reads.end());
  }
}

namespace
{
bool is_partial_order_event_symbol(
  const expr2tc &e,
  const namespacet &ns,
  const std::set<irep_idt> &shared_locals)
{
  return is_symbol2t(e) && is_partial_order_global_type(e->type) &&
         (is_partial_order_global(ns, to_symbol2t(e).thename) ||
          shared_locals.count(to_symbol2t(e).thename));
}

/// The object an assignment to \p lhs writes. A compound assignment to an
/// object narrower than int assigns to its promotion, \c (int)c.
expr2tc strip_lvalue_casts(expr2tc lhs)
{
  while (is_typecast2t(lhs) || is_bitcast2t(lhs))
    lhs = is_typecast2t(lhs) ? to_typecast2t(lhs).from : to_bitcast2t(lhs).from;
  return lhs;
}

bool is_part_of(const expr2tc &e)
{
  return is_index2t(e) || is_member2t(e);
}

bool has_dereference(const expr2tc &e)
{
  bool found = is_dereference2t(e);
  e->foreach_operand(
    [&found](const expr2tc &op) { found = found || has_dereference(op); });
  return found;
}

/// The array or struct that the element or field \p e is part of.
expr2tc whole_object(expr2tc e)
{
  while (is_part_of(e))
    e =
      is_index2t(e) ? to_index2t(e).source_value : to_member2t(e).source_value;
  return e;
}

/// The array or struct an assignment to \p lhs writes part of, or nil.
expr2tc assigned_aggregate(const expr2tc &full_lhs)
{
  const expr2tc lhs = strip_lvalue_casts(full_lhs);
  if (!is_part_of(lhs))
    return expr2tc();
  const expr2tc root = whole_object(lhs);
  return is_symbol2t(root) ? root : expr2tc();
}

/// The pointer an assignment to \p lhs writes through, or nil.
expr2tc assigned_pointer(expr2tc lhs)
{
  lhs = whole_object(strip_lvalue_casts(lhs));
  return is_dereference2t(lhs) ? to_dereference2t(lhs).value : expr2tc();
}

/// The object or choice of objects an already dereferenced \p lhs writes,
/// seen through casts, elements, fields and byte extracts.
expr2tc dereferenced_root(expr2tc lhs)
{
  for (lhs = whole_object(strip_lvalue_casts(lhs)); is_byte_extract2t(lhs);)
    lhs = whole_object(strip_lvalue_casts(to_byte_extract2t(lhs).source_value));
  return lhs;
}

/// The shared objects that \p lhs, a pointer target dereferenced before the
/// assignment (a call's result slot), may name.
void chosen_objects(
  const expr2tc &lhs,
  const std::function<bool(const expr2tc &)> &is_event,
  std::set<expr2tc> &objects)
{
  const expr2tc e = dereferenced_root(lhs);
  if (is_if2t(e))
  {
    chosen_objects(to_if2t(e).true_value, is_event, objects);
    chosen_objects(to_if2t(e).false_value, is_event, objects);
  }
  else if (is_event(e))
    objects.insert(symbol2tc(e->type, to_symbol2t(e).thename));
}

/// The pointer arguments whose targets the memory intrinsic \p call reads
/// inside symex, with no dereference in the program (#7826).
std::vector<expr2tc> intrinsic_read_pointers(const code_function_call2t &call)
{
  if (!is_symbol2t(call.function))
    return {};
  const irep_idt &id = to_symbol2t(call.function).thename;
  if (id == "c:@F@__ESBMC_memcpy" || id == "c:@F@__ESBMC_memmove")
    return {call.operands[1]};
  if (id == "c:@F@__ESBMC_memcmp")
    return {call.operands[0], call.operands[1]};
  if (id == "c:@F@__ESBMC_memchr")
    return {call.operands[0]};
  return {};
}

/// The shared globals \p instruction reads by name, at L0, each with the
/// elements and fields of it that it reads, and the accesses through a
/// pointer it makes, each with the pointer and the element or field it
/// names, or nil for every byte of the pointer's target.
void partial_order_reads(
  const goto_programt::instructiont &instruction,
  const namespacet &ns,
  const std::set<irep_idt> &shared_locals,
  std::map<expr2tc, std::set<expr2tc>> &reads,
  std::vector<std::pair<expr2tc, expr2tc>> &dereferences)
{
  std::function<void(const expr2tc &)> walk, walk_lvalue;
  walk = [&](const expr2tc &e) {
    if (is_nil_expr(e))
      return;
    if (is_address_of2t(e))
      return walk_lvalue(to_address_of2t(e).ptr_obj);
    if (is_dereference2t(whole_object(e)))
    {
      dereferences.emplace_back(to_dereference2t(whole_object(e)).value, e);
      return walk_lvalue(e);
    }
    if (
      is_part_of(e) &&
      is_partial_order_event_symbol(whole_object(e), ns, shared_locals))
    {
      reads[whole_object(e)].insert(e);
      return walk_lvalue(e);
    }
    if (is_partial_order_event_symbol(e, ns, shared_locals))
      reads[e].insert(e);
    e->foreach_operand(walk);
  };
  // What locating an lvalue reads, but not the object it names.
  walk_lvalue = [&](const expr2tc &e) {
    if (is_index2t(e))
    {
      walk(to_index2t(e).index);
      walk_lvalue(to_index2t(e).source_value);
    }
    else if (is_member2t(e))
      walk_lvalue(to_member2t(e).source_value);
    else if (is_dereference2t(e))
      walk(to_dereference2t(e).value);
    else if (!is_symbol2t(e))
      walk(e);
  };

  switch (instruction.type)
  {
  case ASSIGN:
  {
    const code_assign2t &assign = to_code_assign2t(instruction.code);
    walk(assign.source);
    walk_lvalue(assign.target);
    break;
  }
  case FUNCTION_CALL:
  {
    const code_function_call2t &call =
      to_code_function_call2t(instruction.code);
    walk(call.function);
    for (const expr2tc &ptr : intrinsic_read_pointers(call))
      dereferences.emplace_back(ptr, expr2tc());
    for (const expr2tc &arg : call.operands)
      walk(arg);
    if (!is_nil_expr(call.ret))
      walk_lvalue(call.ret);
    break;
  }
  case GOTO:
  case ASSERT:
  case ASSUME:
    walk(instruction.guard);
    break;
  case RETURN:
  case OTHER:
    walk(instruction.code);
    break;
  default:
    break;
  }
}
} // namespace

void execution_statet::record_shared_reads(
  const goto_programt::instructiont &instruction)
{
  if (!partial_order || cur_state->guard.is_false())
    return;

  std::map<expr2tc, std::set<expr2tc>> reads;
  std::vector<std::pair<expr2tc, expr2tc>> dereferences;
  partial_order_reads(instruction, ns, shared_locals, reads, dereferences);
  std::erase_if(reads, [this](const auto &read) {
    return constant_globals.count(to_symbol2t(read.first).thename);
  });
  // Per object, the pointers a read may reach it through, nil for one that
  // always does.
  std::map<expr2tc, std::vector<expr2tc>> through;
  std::vector<std::pair<expr2tc, expr2tc>> live_claims;
  for (const auto &[sym, parts] : reads)
  {
    through[sym].emplace_back();
    widen_pointer_value_set(sym);
  }
  // Inner dereferences first: a pointer field read through a pointer is
  // widened before a dereference of it looks up its value set.
  for (auto it = dereferences.rbegin(); it != dereferences.rend(); ++it)
  {
    const auto &[ptr, access] = *it;
    const std::set<expr2tc> pointees = shared_pointees(ptr);
    for (const expr2tc &sym : pointees)
    {
      if (!reads.count(sym))
        widen_pointer_value_set(sym);
      reads[sym].insert(is_nil_expr(access) ? sym : access);
      live_claims.emplace_back(ptr, sym);
      through[sym].push_back(pointees.size() > 1 ? ptr : expr2tc());
    }
  }

  std::vector<expr2tc> values;
  for (const auto &[sym, parts] : reads)
    values.push_back(fresh_shared_value(sym));
  // After the fresh names, so that an index reading a shared global names
  // the value this instruction reads.
  auto value = values.begin();
  for (const auto &[sym, parts] : reads)
  {
    const expr2tc reached = reached_through(through[sym], sym);
    for (const expr2tc &part : read_footprints(sym, parts))
      target->event(
        cur_state->guard.as_expr(),
        symex_targett::SHARED_READ,
        *value,
        cur_state->source,
        expr2tc(),
        part,
        reached);
    ++value;
  }
  // After the fresh names, so that a shared pointer this instruction reads
  // names the object it reaches.
  for (const auto &[ptr, sym] : live_claims)
    claim_local_live(ptr, sym);
}

std::vector<expr2tc> execution_statet::read_footprints(
  const expr2tc &object,
  const std::set<expr2tc> &parts)
{
  // A whole read is exact without the race check, and costs one event.
  if (parts.size() > 1 && !options.get_bool_option("data-races-check"))
    return {expr2tc()};
  // Under it, a whole read would race with a write to any other part. The
  // events share one value, and each compares only its own part of it.
  std::vector<expr2tc> footprints;
  for (const expr2tc &part : parts)
  {
    footprints.push_back(footprint(part, object));
    if (is_nil_expr(footprints.back()))
      return {expr2tc()};
  }
  return footprints;
}

expr2tc
execution_statet::pointee_field(const expr2tc &root, const expr2tc &pointee)
{
  // Symex does not propagate a pointer to a field into the callee it is
  // passed to, so take the offset from the value set.
  expr2tc ptr = to_dereference2t(root).value;
  cur_state->top().level1.rename(ptr);
  value_setst::valuest dest;
  cur_state->value_set.get_reference_set(dereference2tc(root->type, ptr), dest);
  std::optional<BigInt> offset;
  for (const expr2tc &obj : dest)
  {
    switch (obj->expr_id)
    {
    case expr2t::object_descriptor_id:
      break;
    // Dereference turns these into an invalid object, never the pointee.
    case expr2t::unknown_id:
    case expr2t::invalid_id:
      continue;
    default:
      return expr2tc();
    }
    const object_descriptor2t &desc = to_object_descriptor2t(obj);
    const expr2tc object = whole_object(desc.object);
    if (
      !is_symbol2t(object) ||
      to_symbol2t(object).thename != to_symbol2t(pointee).thename)
      continue;
    if (
      !is_constant_int2t(desc.offset) ||
      (offset && *offset != to_constant_int2t(desc.offset).value))
      return expr2tc();
    offset = to_constant_int2t(desc.offset).value;
  }
  if (!offset)
    return expr2tc();
  const std::vector<std::string> paths =
    member_paths_at_offset(pointee->type, *offset, root->type, ns);
  if (paths.size() != 1 || paths[0].find('[') != std::string::npos)
    return expr2tc();
  expr2tc field = pointee;
  std::istringstream names(paths[0].substr(1));
  for (std::string name; std::getline(names, name, '.');)
  {
    const std::optional<unsigned int> n =
      is_struct_type(field->type)
        ? struct_union_get_component_number(field->type, name)
        : std::nullopt;
    if (!n)
      return expr2tc();
    field = member2tc(to_struct_type(field->type).members[*n], field, name);
  }
  return field;
}

expr2tc
execution_statet::pointee_element(const expr2tc &root, const expr2tc &pointee)
{
  if (is_nil_expr(pointee) || !is_dereference2t(root))
    return expr2tc();
  // A pointer into a struct, as `&t->tid` passed to pthread_create, names
  // the field at its offset.
  if (is_struct_type(pointee->type) && root->type != pointee->type)
    return pointee_field(root, pointee);
  if (!is_array_type(pointee->type))
    return expr2tc();
  const type2tc &element = to_array_type(pointee->type).subtype;
  BigInt size;
  try
  {
    size = type_byte_size(element);
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
    return expr2tc();
  }
  // A malloc'd object is an array of bytes: an access of another type names
  // the bytes from its offset, the memory model's byte view (#11730).
  if (size == 0 || (element != root->type && size != 1))
    return expr2tc();
  const type2tc index = get_int64_type();
  // Renaming does not dereference a pointer loaded through another, such as
  // ts[i] in ts[i]->tid.
  expr2tc ptr = to_dereference2t(root).value;
  if (has_dereference(ptr))
    dereference(ptr, dereferencet::READ, true);
  // The solver encodes an offset at the address width, whatever its type.
  expr2tc offset = typecast2tc(
    index, pointer_offset2tc(get_int_type(config.ansi_c.address_width), ptr));
  cur_state->rename(offset);
  simplify(offset);
  if (!is_constant_int2t(offset))
    offset = name_here(offset);
  if (element != root->type)
    return type_byte_size(root->type) == 0
             ? expr2tc()
             : index2tc(root->type, pointee, offset);
  return index2tc(
    element, pointee, div2tc(index, offset, constant_int2tc(index, size)));
}

expr2tc execution_statet::footprint(const expr2tc &part, const expr2tc &pointee)
{
  const expr2tc root = whole_object(part);
  const bool through_pointee = !is_nil_expr(pointee) &&
                               is_dereference2t(root) &&
                               root->type == pointee->type;
  const expr2tc element =
    through_pointee ? expr2tc() : pointee_element(root, pointee);
  if (
    is_nil_expr(element) &&
    !(is_part_of(part) && (is_symbol2t(root) || through_pointee)))
    return expr2tc();
  expr2tc renamed = part;
  expr2tc *e = &renamed;
  for (; is_part_of(*e);)
    if (is_index2t(*e))
    {
      expr2tc &index = to_index2t(*e).index;
      if (has_dereference(index))
        dereference(index, dereferencet::READ, true);
      cur_state->rename(index);
      e = &to_index2t(*e).source_value;
    }
    else
      e = &to_member2t(*e).source_value;
  if (through_pointee)
    *e = pointee;
  else if (!is_nil_expr(element))
    *e = element;
  // Renaming does not dereference, and an access with no footprint is
  // taken to touch the whole object.
  return has_dereference(renamed) ? expr2tc() : renamed;
}

void execution_statet::widen_pointer_value_set(const expr2tc &object)
{
  if (pointer_values.empty())
    pointer_values = partial_order_pointer_values(goto_functions, ns);

  auto &pointers = art1->partial_order_pointers;
  for (const expr2tc &sym : partial_order_pointers_in(object))
  {
    const irep_idt name = partial_order_pointer_name(sym);
    pointers.read.insert(name);
    std::vector<expr2tc> values;
    const auto assigned = pointer_values.find(name);
    if (assigned != pointer_values.end())
      values = assigned->second;
    const auto targets = pointers.targets.find(name);
    if (targets != pointers.targets.end())
      values.insert(
        values.end(), targets->second.begin(), targets->second.end());
    // A global has its initialiser; a heap object's pointer fields have no
    // value until a write, which runs symex again if this read missed it.
    if (values.empty())
      continue;

    const expr2tc choice = symbol2tc(get_bool_type(), "partial_order$choice");
    expr2tc lhs = sym;
    expr2tc rhs = typecast2tc(sym->type, values.front());
    for (size_t i = 1; i < values.size(); ++i)
      rhs = if2tc(sym->type, choice, typecast2tc(sym->type, values[i]), rhs);
    // Value sets hold L1 names; an L0 name would be a second pointer object.
    cur_state->top().level1.rename(lhs);
    cur_state->top().level1.rename(rhs);
    cur_state->value_set.assign(lhs, rhs);
  }
}

static bool is_join_call(const goto_programt::instructiont &instruction)
{
  if (!instruction.is_function_call())
    return false;
  const expr2tc &f = to_code_function_call2t(instruction.code).function;
  return is_symbol2t(f) &&
         to_symbol2t(f).thename.as_string().starts_with("c:@F@pthread_join");
}

static bool is_heap_symbol(const expr2tc &e)
{
  // alloca's objects are symex_dynamic::alloca::dynamic_*.
  return is_symbol2t(e) && to_symbol2t(e).thename.as_string().starts_with(
                             "symex_dynamic::dynamic_");
}

static bool is_heap_object(const expr2tc &e)
{
  return is_heap_symbol(e) &&
         (is_partial_order_global_type(e->type) || is_mutex_type(e->type));
}

/// A lock is named by its own object, which a lock through a pointer to it
/// resolves, so a global one records no event of its own.
static bool is_global_lock(const expr2tc &e, const namespacet &ns)
{
  return is_symbol2t(e) && is_pthread_sync_type(e->type) &&
         is_partial_order_global(ns, to_symbol2t(e).thename);
}

/// A pointer whose value set holds \p object, an entry of a value set, or nil
/// if \p object is not unknown, invalid, null, part of a shared global or of a
/// local in \p shared_locals, a heap object, a global lock, a string literal
/// or a function. The scope check admits only user functions.
/// Dereference turns an unknown or invalid entry into an invalid object, never
/// a shared one; an extern pointer with no definition, as glibc's `stdin` is
/// once its declaration conflicts with the operational model's, holds one.
/// A call without a body may return one too, which the caller rejects.
static expr2tc pointer_to(
  const expr2tc &object,
  const namespacet &ns,
  const std::set<irep_idt> &shared_locals,
  const type2tc &type)
{
  if (is_unknown2t(object) || is_invalid2t(object))
    return unknown2tc(type);
  if (!is_object_descriptor2t(object))
    return expr2tc();
  const object_descriptor2t &d = to_object_descriptor2t(object);
  if (is_null_object2t(d.object))
    return symbol2tc(type, "NULL");
  // A string literal is read-only, so every thread sees the same characters.
  const bool literal = is_constant_string2t(d.object);
  if (
    !literal && !is_global_lock(d.object, ns) &&
    !is_partial_order_event_symbol(d.object, ns, shared_locals) &&
    !is_heap_object(d.object) && !is_code_type(d.object->type))
    return expr2tc();
  // A local's events and liveness are named by its level-1 instance, and a
  // reader in another frame must not rename it again.
  const expr2tc obj =
    is_symbol2t(d.object) && !shared_locals.count(to_symbol2t(d.object).thename)
      ? symbol2tc(d.object->type, to_symbol2t(d.object).thename)
      : d.object;
  const expr2tc address = address_of2tc(obj->type, obj);
  if (
    is_constant_int2t(d.offset) && to_constant_int2t(d.offset).value.is_zero())
    return address;
  const expr2tc offset = is_constant_int2t(d.offset)
                           ? d.offset
                           : symbol2tc(d.offset->type, "partial_order$offset");
  const type2tc bytes = pointer_type2tc(get_uint8_type());
  return add2tc(bytes, typecast2tc(bytes, address), offset);
}

void execution_statet::collect_pointer_targets(const expr2tc &lhs)
{
  expr2tc target = strip_lvalue_casts(lhs);
  while (is_member2t(target))
    target = to_member2t(target).source_value;
  // The scope check gathers a join result's values, and allows only NULL.
  if (
    cur_state->guard.is_false() || !is_event_object(target) ||
    (is_pointer_type(target->type) && is_join_call(*cur_state->source.pc)))
    return;

  // A call without a body may return an unknown pointer. A return from one
  // with a body runs at its call, and the body's own writes were checked.
  const bool checked =
    cur_state->source.pc->is_assign() ||
    (cur_state->call_stack.size() > 1 &&
     cur_state->top().calling_location.pc == cur_state->source.pc);
  const expr2tc whole = symbol2tc(target->type, to_symbol2t(target).thename);
  for (const expr2tc &pointer : partial_order_pointers_in(whole))
  {
    const irep_idt name = partial_order_pointer_name(pointer);
    expr2tc ptr = pointer;
    cur_state->top().level1.rename(ptr);
    value_setst::valuest objects;
    cur_state->value_set.get_value_set(ptr, objects);
    for (const expr2tc &object : objects)
    {
      const bool unknown = is_unknown2t(object) || is_invalid2t(object);
      if (
        (unknown && !checked) ||
        !add_pointer_target(name, object, pointer->type))
      {
        log_error(
          "--partial-order does not support a global pointer assigned other "
          "than a global's address yet, at {}",
          cur_state->source.pc->location.as_string());
        abort();
      }
    }
  }
}

bool execution_statet::add_pointer_target(
  const irep_idt &name,
  const expr2tc &object,
  const type2tc &type)
{
  const expr2tc value = pointer_to(object, ns, shared_locals, type);
  if (is_nil_expr(value))
    return false;
  add_target(name, value);
  if (!is_unknown2t(value))
  {
    const expr2tc &pointee = to_object_descriptor2t(object).object;
    if (is_heap_object(pointee))
      share_heap_object(to_symbol2t(pointee).thename);
  }
  return true;
}

void execution_statet::add_target(const irep_idt &name, const expr2tc &value)
{
  auto &pointers = art1->partial_order_pointers;
  if (pointers.targets[name].insert(value).second && pointers.read.count(name))
    pointers.stale = true;
}

void execution_statet::share_heap_object(const irep_idt &heap)
{
  // Accesses made before it was known to be shared were not events.
  if (art1->partial_order_pointers.heap.insert(heap).second)
    art1->partial_order_pointers.stale = true;
}

void execution_statet::share_stored_heap_objects(const expr2tc &value)
{
  if (cur_state->guard.is_false() || !is_pointer_type(value->type))
    return;
  expr2tc ptr = value;
  cur_state->top().level1.rename(ptr);
  value_setst::valuest objects;
  cur_state->value_set.get_value_set(ptr, objects);
  for (const expr2tc &object : objects)
    if (
      is_object_descriptor2t(object) &&
      is_heap_object(to_object_descriptor2t(object).object))
      share_heap_object(
        to_symbol2t(to_object_descriptor2t(object).object).thename);
}

/// The pointer a user call to pthread_create or thrd_create passes its
/// thread, or nil. The scope check accepts a value, a shared local's address,
/// a pointer and the address of a part of a pointer's target; only the
/// pointer's targets are unknown until symex.
static expr2tc
thread_arg_pointer(const goto_programt::instructiont &instruction)
{
  const code_function_call2t &call = to_code_function_call2t(instruction.code);
  const irep_idt name = is_symbol2t(call.function)
                          ? to_symbol2t(call.function).thename
                          : irep_idt();
  if (
    (name != "c:@F@pthread_create" && name != "c:@F@thrd_create") ||
    file_operations::is_bundled_source(
      instruction.location.get_file().as_string()))
    return expr2tc();
  expr2tc arg = call.operands.back();
  while (is_typecast2t(arg))
    arg = to_typecast2t(arg).from;
  return is_pointer_type(arg->type) &&
             (!is_address_of2t(arg) || has_dereference(arg))
           ? arg
           : expr2tc();
}

void execution_statet::share_thread_arg_targets(
  const goto_programt::instructiont &instruction)
{
  expr2tc arg = thread_arg_pointer(instruction);
  if (is_nil_expr(arg) || cur_state->guard.is_false())
    return;
  if (has_dereference(arg))
    dereference(arg, dereferencet::READ, true);
  cur_state->top().level1.rename(arg);
  value_setst::valuest objects;
  cur_state->value_set.get_value_set(arg, objects);
  for (const expr2tc &object : objects)
  {
    const expr2tc pointee = is_object_descriptor2t(object)
                              ? to_object_descriptor2t(object).object
                              : expr2tc();
    if (is_nil_expr(pointee) || is_null_object2t(pointee))
      continue;
    if (is_heap_object(pointee))
      share_heap_object(to_symbol2t(pointee).thename);
    else if (
      !is_symbol2t(pointee) ||
      !is_event_object(symbol2tc(pointee->type, to_symbol2t(pointee).thename)))
    {
      log_error(
        "--partial-order does not support a thread argument that may point "
        "to a local yet, at {}",
        cur_state->source.pc->location.as_string());
      abort();
    }
  }
}

bool execution_statet::is_event_object(const expr2tc &e) const
{
  if (is_symbol2t(e) && constant_globals.count(to_symbol2t(e).thename))
    return false;
  return is_partial_order_event_symbol(e, ns, shared_locals) ||
         (is_symbol2t(e) &&
          art1->partial_order_pointers.heap.count(to_symbol2t(e).thename));
}

expr2tc execution_statet::hidden_object(
  const std::string &name,
  const type2tc &type) const
{
  const irep_idt id = name;
  // Merging paths looks up the type of every name a branch assigned.
  if (!ns.lookup(id))
  {
    symbolt sym;
    sym.set_type(type);
    sym.id = id;
    sym.name = id;
    art1->permanent_context.move(sym);
  }
  return symbol2tc(type, id);
}

expr2tc execution_statet::live_object(const irep_idt &object) const
{
  return hidden_object("__ESBMC_po_live$" + id2string(object), get_bool_type());
}

expr2tc execution_statet::local_live_object(const symbol2t &local) const
{
  return live_object(
    id2string(local.thename) + "$" + std::to_string(local.level1_num) + "$" +
    std::to_string(local.thread_num));
}

expr2tc execution_statet::size_object(const irep_idt &object) const
{
  return hidden_object("__ESBMC_po_size$" + id2string(object), size_type2());
}

void execution_statet::record_allocations(size_t before)
{
  auto &pointers = art1->partial_order_pointers;
  for (auto it = std::next(dynamic_memory.begin(), before);
       it != dynamic_memory.end();
       ++it)
  {
    if (it->auto_deallocd)
      continue;
    const irep_idt id = "symex_dynamic::" + it->name;
    expr2tc object;
    std::function<void(const expr2tc &)> find = [&](const expr2tc &e) {
      if (is_symbol2t(e) && to_symbol2t(e).thename == id)
        object = symbol2tc(e->type, id);
      else
        e->foreach_operand(find);
    };
    find(it->obj);
    assert(!is_nil_expr(object));
    pointers.heap_objects[id] = object;
    if (!pointers.heap.count(id))
      continue;
    pointers.allocated.emplace(id, active_thread);
    // A thread that symex ran earlier reads the size from this write; the
    // operational model's size is in this thread's state alone.
    const type2tc sizes = array_type2tc(size_type2(), expr2tc(), true);
    record_flag_write(
      size_object(id),
      index2tc(
        size_type2(),
        symbol2tc(sizes, alloc_size_arr_name),
        pointer_object2tc(
          pointer_type2(), address_of2tc(object->type, object))));
    // A thread may read the object before main's first store to it.
    write_nondet(object);
    record_flag_write(live_object(id), gen_true_expr());
  }
}

void execution_statet::add_memory_leak_checks()
{
  if (memory_leak_check && partial_order && threads_state.size() > 1)
  {
    log_error(
      "--partial-order does not support a leak check after a spawn yet, at {}",
      cur_state->source.pc->location.as_string());
    abort();
  }
  goto_symext::add_memory_leak_checks();
}

void execution_statet::add_end_memory_leak_checks()
{
  if (!memory_leak_check)
    return;
  // The operational model's valid bits are renamed in thread order, so they
  // hold every thread's frees once all have run.
  std::vector<expr2tc> no_halt;
  for (const auto &step :
       static_cast<symex_target_equationt &>(*target).SSA_steps)
    if (step.type == symex_targett::HALT && !step.ignore)
      no_halt.push_back(not2tc(step.guard));
  switch_to_thread(0);
  cur_state->guard.make_true();
  cur_state->guard.add(conjunction(no_halt));
  goto_symext::add_memory_leak_checks();
}

void execution_statet::write_nondet(const expr2tc &object)
{
  symex_assign(
    code_assign2tc(object, gen_nondet(object->type)), true, guard2tc());
}

void execution_statet::record_heap_initial_writes()
{
  const auto &pointers = art1->partial_order_pointers;
  for (const irep_idt &id : pointers.heap)
  {
    write_nondet(pointers.heap_objects.at(id));
    record_flag_write(live_object(id), gen_false_expr());
    record_flag_write(size_object(id), gen_nondet(size_type2()));
  }
}

expr2tc execution_statet::shared_heap_size(const expr2tc &object)
{
  if (
    !partial_order || !is_symbol2t(object) || cur_state->guard.is_false() ||
    !art1->partial_order_pointers.heap.count(to_symbol2t(object).thename))
    return expr2tc();
  // Only the allocating thread's state holds the operational model's size:
  // another thread sees the state its predecessor ended in, which lacks the
  // allocation if that predecessor later halted on the allocation's path.
  const auto &allocated = art1->partial_order_pointers.allocated;
  const auto it = allocated.find(to_symbol2t(object).thename);
  if (it != allocated.end() && it->second == active_thread)
    return expr2tc();
  const expr2tc size =
    fresh_shared_value(size_object(to_symbol2t(object).thename));
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_READ,
    size,
    cur_state->source);
  return size;
}

expr2tc execution_statet::shared_heap_live(const expr2tc &object)
{
  if (
    !partial_order || !is_symbol2t(object) || cur_state->guard.is_false() ||
    !art1->partial_order_pointers.heap.count(to_symbol2t(object).thename))
    return expr2tc();
  const expr2tc live =
    fresh_shared_value(live_object(to_symbol2t(object).thename));
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_READ,
    live,
    cur_state->source);
  return live;
}

void execution_statet::invalidate_object(const expr2tc &ptr)
{
  goto_symext::invalidate_object(ptr);
  if (!partial_order || cur_state->guard.is_false())
    return;
  auto &pointers = art1->partial_order_pointers;
  for (const expr2tc &sym : shared_pointees(ptr))
  {
    const irep_idt &id = to_symbol2t(sym).thename;
    if (!pointers.heap.count(id))
      continue;
    if (
      memory_leak_check && !pointers.allocated.count(id) &&
      pointers.free_before_allocation.empty())
      pointers.free_before_allocation =
        cur_state->source.pc->location.as_string();
    expr2tc points_to = same_object2tc(ptr, address_of2tc(sym->type, sym));
    cur_state->rename(points_to);
    const expr2tc flag = live_object(to_symbol2t(sym).thename);
    const expr2tc old = fresh_shared_value(flag);
    record_flag_write(
      flag, if2tc(get_bool_type(), points_to, gen_false_expr(), old), old);
  }
}

expr2tc execution_statet::points_to(const expr2tc &ptr, const expr2tc &object)
{
  // Renaming does not dereference a pointer loaded through another, such as
  // ts[i] in ts[i]->tid, and the solver cannot encode a dereference.
  expr2tc loaded = ptr;
  if (has_dereference(loaded))
    dereference(loaded, dereferencet::READ, true);
  expr2tc same = same_object2tc(loaded, address_of2tc(object->type, object));
  cur_state->rename(same);
  return same;
}

expr2tc execution_statet::reached_through(
  const std::vector<expr2tc> &pointers,
  const expr2tc &object)
{
  std::vector<expr2tc> reached;
  for (const expr2tc &ptr : pointers)
  {
    if (is_nil_expr(ptr))
      return expr2tc();
    reached.push_back(points_to(ptr, object));
  }
  return disjunction(reached);
}

std::set<expr2tc> execution_statet::shared_pointees(const expr2tc &ptr)
{
  std::set<expr2tc> pointees;
  expr2tc tmp = ptr;
  if (!is_pointer_type(tmp->type))
    return pointees;
  // A pointer loaded from a heap object is a member of a byte array until
  // dereferenced, and the value set keeps its targets under the array's name.
  if (has_dereference(tmp))
    dereference(tmp, dereferencet::READ, true);
  // The value set is keyed by L1 names.
  cur_state->top().level1.rename(tmp);
  value_setst::valuest dest;
  cur_state->value_set.get_reference_set(
    dereference2tc(to_pointer_type(tmp->type).subtype, tmp), dest);

  for (const expr2tc &obj : dest)
  {
    if (!is_object_descriptor2t(obj))
      continue;
    const expr2tc root = whole_object(to_object_descriptor2t(obj).object);
    if (!is_symbol2t(root))
      continue;
    const expr2tc sym = symbol2tc(root->type, to_symbol2t(root).thename);
    // A local keeps the frame of the thread that owns it.
    if (shared_locals.count(to_symbol2t(sym).thename))
      pointees.insert(root);
    else if (is_event_object(sym))
      pointees.insert(sym);
  }
  return pointees;
}

expr2tc execution_statet::fresh_shared_value(expr2tc sym)
{
  cur_state->top().level1.rename(sym);
  cur_state->level2.retire(renaming::level2t::name_record(to_symbol2t(sym)));
  cur_state->level2.get_ident_name(sym);
  // As an assignment names it: a solver that keys arrays by expression, not
  // by name, would otherwise see two arrays for one VLA (#10990).
  cur_state->rename_own_type(sym);
  return sym;
}

std::set<expr2tc> execution_statet::updated_objects(const expr2tc &target)
{
  const expr2tc pointer = assigned_pointer(target);
  if (!is_nil_expr(pointer))
    return shared_pointees(pointer);
  std::set<expr2tc> written;
  const expr2tc aggregate = assigned_aggregate(target);
  if (!is_nil_expr(aggregate) && is_event_object(aggregate))
    written.insert(aggregate);
  else if (!is_symbol2t(whole_object(strip_lvalue_casts(target))))
    chosen_objects(
      target, [this](const expr2tc &e) { return is_event_object(e); }, written);
  return written;
}

bool execution_statet::partial_order_update(
  const expr2tc &code,
  const bool hidden,
  const guard2tc &guard)
{
  const code_assign2t &assign = to_code_assign2t(code);
  const std::set<expr2tc> written = updated_objects(assign.target);
  if (written.empty())
    return false;
  const expr2tc pointer = assigned_pointer(assign.target);

  // Evaluate the value, the indices and the pointer first: what they read of
  // a written object was recorded as a separate read, which another thread's
  // write may follow before the update.
  expr2tc lhs = assign.target;
  std::function<void(expr2tc &)> snapshot_operands = [&](expr2tc &e) {
    if (is_typecast2t(e))
      snapshot_operands(to_typecast2t(e).from);
    else if (is_bitcast2t(e))
      snapshot_operands(to_bitcast2t(e).from);
    else if (is_index2t(e))
    {
      index2t &index = to_index2t(e);
      snapshot_operands(index.source_value);
      if (!is_constant_int2t(index.index))
        index.index = materialise_old_snapshot(index.index, guard);
    }
    else if (is_member2t(e))
      snapshot_operands(to_member2t(e).source_value);
    else if (is_dereference2t(e) && !is_symbol2t(to_dereference2t(e).value))
      to_dereference2t(e).value =
        materialise_old_snapshot(to_dereference2t(e).value, guard);
  };
  snapshot_operands(lhs);
  const expr2tc value = materialise_old_snapshot(assign.source, guard);
  // A write through a pointer to one of several objects leaves the others
  // with their old value, so it updates each of them. Through a pointer to
  // the whole of an object, it names the same fields as a write to the
  // object itself.
  std::vector<std::tuple<expr2tc, expr2tc, expr2tc>> updates;
  if (!cur_state->guard.is_false())
    for (const expr2tc &sym : written)
    {
      claim_local_live(pointer, sym);
      const expr2tc part = footprint(strip_lvalue_casts(lhs), sym);
      updates.emplace_back(sym, fresh_shared_value(sym), part);
    }
  share_stored_heap_objects(assign.source);
  // Before the assignment, so the pointer names the object it wrote.
  std::map<expr2tc, expr2tc> touches;
  if (!is_nil_expr(pointer) && written.size() > 1)
    for (const expr2tc &sym : written)
      touches[sym] = points_to(pointer, sym);
  goto_symext::symex_assign(code_assign2tc(lhs, value), hidden, guard);
  for (auto &[sym, old, part] : updates)
  {
    collect_pointer_targets(sym);
    const expr2tc reached = touches[sym];
    cur_state->top().level1.rename(sym);
    cur_state->level2.get_ident_name(sym);
    cur_state->rename_own_type(sym);
    target->event(
      cur_state->guard.as_expr(),
      symex_targett::SHARED_WRITE,
      sym,
      cur_state->source,
      old,
      part,
      reached);
  }
  return true;
}

void execution_statet::record_shared_write(const expr2tc &code)
{
  if (is_nil_expr(code) || cur_state->guard.is_false())
    return;

  expr2tc sym = strip_lvalue_casts(to_code_assign2t(code).target);
  if (!is_symbol2t(sym))
    return;
  cur_state->get_original_name(sym);
  if (!is_event_object(sym))
    return;

  cur_state->top().level1.rename(sym);
  cur_state->level2.get_ident_name(sym);
  cur_state->rename_own_type(sym);
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_WRITE,
    sym,
    cur_state->source);
}

void execution_statet::symex_decl(const expr2tc &code)
{
  goto_symext::symex_decl(code);
  record_local_lifetime(to_code_decl2t(code).value, true);
}

void execution_statet::record_frame_ends(const irep_idt &function)
{
  const auto it = goto_functions.function_map.find(function);
  if (!partial_order || it == goto_functions.function_map.end())
    return;
  std::set<irep_idt> names;
  for (const irep_idt &name : to_code_type(it->second.type).argument_names)
    names.insert(name);
  for (const auto &local : cur_state->top().local_variables)
    names.insert(local.base_name);
  for (const irep_idt &name : names)
    record_local_lifetime(name, false);
}

void execution_statet::record_local_lifetime(const irep_idt &name, bool live)
{
  if (!partial_order || cur_state->guard.is_false())
    return;
  if (!shared_locals.count(name))
    return;
  expr2tc local = symbol2tc(get_empty_type(), name);
  cur_state->top().level1.get_ident_name(local);
  record_flag_write(
    local_live_object(to_symbol2t(local)),
    live ? gen_true_expr() : gen_false_expr());
}

void execution_statet::record_flag_write(
  expr2tc flag,
  const expr2tc &value,
  const expr2tc &old)
{
  goto_symext::symex_assign(code_assign2tc(flag, value), true);
  cur_state->top().level1.rename(flag);
  cur_state->level2.get_ident_name(flag);
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_WRITE,
    flag,
    cur_state->source,
    old);
}

void execution_statet::claim_local_live(
  const expr2tc &ptr,
  const expr2tc &local)
{
  if (
    is_nil_expr(ptr) || cur_state->guard.is_false() ||
    !is_foreign_shared_local(local))
    return;
  const symbol2t &sym = to_symbol2t(local);
  // A __thread object lives as long as its thread, which the default mode
  // does not check either.
  const symbolt *symbol = ns.lookup(sym.thename);
  if (symbol && symbol->is_thread_local)
    return;
  const expr2tc live = fresh_shared_value(local_live_object(sym));
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_READ,
    live,
    cur_state->source);
  claim(
    or2tc(not2tc(points_to(ptr, local)), live),
    "dereference failure: accessed expired variable pointer `" +
      get_pretty_name(sym.thename.as_string()) + "'");
}

bool execution_statet::is_foreign_shared_local(const expr2tc &sym) const
{
  return partial_order && shared_locals.count(to_symbol2t(sym).thename) &&
         to_symbol2t(sym).thread_num != active_thread;
}

void execution_statet::record_thread_event(
  symex_targett::step_typet type,
  const expr2tc &tid)
{
  if (!partial_order || cur_state->guard.is_false())
    return;
  target->event(cur_state->guard.as_expr(), type, tid, cur_state->source);
}

bool execution_statet::halt_thread_at_bound(const expr2tc &cond)
{
  if (!partial_order)
    return false;
  guard2tc guard = cur_state->guard;
  guard.add(cond);
  target->event(
    guard.as_expr(), symex_targett::HALT, expr2tc(), cur_state->source);
  if (!cur_state->call_stack.empty())
    cur_state->top().halted = true;
  return true;
}

void execution_statet::record_atomic_event(
  symex_targett::step_typet type,
  const goto_programt::instructiont &instruction)
{
  // The operational model's own atomic sections guard its bookkeeping, which
  // --partial-order renames sequentially rather than as events. Those of
  // pthread_once, the semaphore and the barrier calls guard the user's
  // once_control, sem_t or pthread_barrier_t, whose accesses are events.
  static const std::set<irep_idt> user_object_models{
    "c:@F@pthread_once",
    "c:@F@sem_init",
    "c:@F@sem_destroy",
    "c:@F@sem_post",
    "c:@F@sem_trywait",
    "c:@F@sem_wait_nocheck",
    "c:@F@pthread_barrier_init",
    "c:@F@pthread_barrier_destroy",
    "c:pthread_lib.c@F@__ESBMC_barrier_wait_impl"};
  if (
    !partial_order || cur_state->guard.is_false() ||
    (file_operations::is_bundled_source(
       instruction.location.get_file().as_string()) &&
     user_object_models.count(instruction.function) == 0))
    return;
  target->event(cur_state->guard.as_expr(), type, expr2tc(), cur_state->source);
}

void execution_statet::symex_call(
  reachability_treet &art,
  const goto_programt::instructiont &instruction)
{
  if (
    partial_order_join(instruction) || partial_order_mutex(instruction) ||
    partial_order_exit(instruction) || partial_order_cancel(instruction))
    return;
  if (partial_order)
  {
    share_thread_arg_targets(instruction);
    claim_unlocked_at_destroy(instruction);
    read_ended_at_detach(instruction);
  }

  const expr2tc &function = to_code_function_call2t(instruction.code).function;
  const irep_idt name =
    is_symbol2t(function) ? to_symbol2t(function).thename : irep_idt();
  if (name == "c:@F@__ESBMC_really_atomic_begin")
    record_atomic_event(symex_targett::ATOMIC_BEGIN, instruction);
  else if (name == "c:@F@__ESBMC_really_atomic_end")
    record_atomic_event(symex_targett::ATOMIC_END, instruction);
  goto_symext::symex_step(art);
}

bool execution_statet::partial_order_exit(
  const goto_programt::instructiont &instruction)
{
  const code_function_call2t &call = to_code_function_call2t(instruction.code);
  if (!partial_order || !is_symbol2t(call.function))
    return false;
  const irep_idt &name = to_symbol2t(call.function).thename;
  // The operational model's trampoline ends every thread this way.
  const bool terminate = name == "c:@F@__ESBMC_terminate_thread" &&
                         !file_operations::is_bundled_source(
                           instruction.location.get_file().as_string());
  if (name == "c:@F@__ESBMC_terminate_thread" && !terminate)
  {
    // The trampoline stored what the start function returned.
    const symbolt *values = ns.lookup("c:@__ESBMC_pthread_end_values");
    const type2tc type = migrate_symbol_type(*values);
    record_end_value(index2tc(
      to_array_type(type).subtype,
      symbol2tc(type, values->id),
      constant_int2tc(index_type2(), BigInt(active_thread))));
    return false;
  }
  if (name != "c:@F@pthread_exit" && !terminate)
    return false;

  if (!terminate)
    record_end_value(call.operands.at(0));
  else
    record_thread_ended();
  cur_state->guard.make_false();
  cur_state->source.pc++;
  return true;
}

bool execution_statet::partial_order_cancel(
  const goto_programt::instructiont &instruction)
{
  const code_function_call2t &call = to_code_function_call2t(instruction.code);
  if (!partial_order || !is_symbol2t(call.function))
    return false;
  const irep_idt &name = to_symbol2t(call.function).thename;
  if (name == "c:@F@pthread_testcancel")
    cancel_point();
  else if (name != "c:@F@pthread_cancel")
    return false;
  else if (!cur_state->guard.is_false())
  {
    expr2tc tid = call.operands.at(0);
    dereference(tid, dereferencet::READ);
    cur_state->rename(tid);
    simplify(tid);
    if (!is_constant_int2t(tid))
    {
      log_error(
        "--partial-order does not support a pthread_cancel on a thread id "
        "that is not a constant yet, at {}",
        instruction.location.as_string());
      abort();
    }
    // An id no spawn has returned names no thread, and the request is lost.
    const BigInt &k = to_constant_int2t(tid).value;
    if (k < threads_state.size())
      record_flag_write(cancel_object(k.to_uint64()), gen_true_expr());
    return_zero(call);
  }
  cur_state->source.pc++;
  return true;
}

expr2tc execution_statet::cancel_object(unsigned int tid) const
{
  return hidden_object(
    "__ESBMC_po_cancel$" + std::to_string(tid), get_bool_type());
}

void execution_statet::clear_thread_flags(unsigned int tid)
{
  if (cur_state->guard.is_false())
    return;
  if (cancels)
    record_flag_write(cancel_object(tid), gen_false_expr());
  if (detaches)
    record_flag_write(ended_object(tid), gen_false_expr());
}

expr2tc execution_statet::ended_object(unsigned int tid) const
{
  return hidden_object(
    "__ESBMC_po_ended$" + std::to_string(tid), get_bool_type());
}

void execution_statet::record_thread_ended()
{
  if (detaches && !cur_state->guard.is_false())
    record_flag_write(ended_object(active_thread), gen_true_expr());
}

void execution_statet::read_ended_at_detach(
  const goto_programt::instructiont &instruction)
{
  const code_function_call2t &call = to_code_function_call2t(instruction.code);
  if (
    !detaches || cur_state->guard.is_false() || !is_symbol2t(call.function) ||
    to_symbol2t(call.function).thename != "c:@F@pthread_detach")
    return;
  expr2tc tid = call.operands.at(0);
  dereference(tid, dereferencet::READ);
  cur_state->rename(tid);
  simplify(tid);
  // The model answers ESRCH from this array, which symex would otherwise
  // fill in its own thread order; each thread's hidden flag is an event.
  const symbolt *ended = ns.lookup("c:@__ESBMC_pthread_thread_ended");
  const type2tc type = migrate_symbol_type(*ended);
  for (unsigned int k = 0; k < threads_state.size(); ++k)
  {
    expr2tc named = equality2tc(tid, constant_int2tc(tid->type, BigInt(k)));
    simplify(named);
    if (k == active_thread || is_false(named))
      continue;
    expr2tc flag = fresh_shared_value(ended_object(k));
    target->event(
      and2tc(cur_state->guard.as_expr(), named),
      symex_targett::SHARED_READ,
      flag,
      cur_state->source);
    const expr2tc slot = index2tc(
      to_array_type(type).subtype,
      symbol2tc(type, ended->id),
      constant_int2tc(index_type2(), BigInt(k)));
    goto_symext::symex_assign(
      code_assign2tc(slot, if2tc(slot->type, named, flag, slot)), true);
  }
}

void execution_statet::cancel_point()
{
  if (!cancels || cur_state->guard.is_false())
    return;
  expr2tc cancel = fresh_shared_value(cancel_object(active_thread));
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_READ,
    cancel,
    cur_state->source);
  // Only this thread writes its slot, so symex's thread order keeps it.
  if (const symbolt *states = ns.lookup("c:@__ESBMC_pthread_cancelstate"))
  {
    const type2tc type = migrate_symbol_type(*states);
    expr2tc state = index2tc(
      to_array_type(type).subtype,
      symbol2tc(type, states->id),
      constant_int2tc(index_type2(), BigInt(active_thread)));
    cur_state->rename(state);
    // PTHREAD_CANCEL_ENABLE
    cancel = and2tc(cancel, equality2tc(state, gen_zero(state->type)));
  }
  const guard2tc running = cur_state->guard;
  cur_state->guard.add(cancel);
  // PTHREAD_CANCELED
  record_end_value(
    constant_int2tc(get_int_type(config.ansi_c.pointer_width()), BigInt(-1)));
  cur_state->guard = running;
  cur_state->guard.add(not2tc(cancel));
  if (!cur_state->call_stack.empty())
    cur_state->top().halted = true;
}

expr2tc execution_statet::end_value_object(unsigned int tid) const
{
  return hidden_object(
    "__ESBMC_po_end$" + std::to_string(tid), pointer_type2tc(get_empty_type()));
}

void execution_statet::record_end_value(const expr2tc &value)
{
  if (cur_state->guard.is_false())
    return;
  record_thread_ended();
  expr2tc sym = end_value_object(active_thread);
  goto_symext::symex_assign(
    code_assign2tc(sym, typecast2tc(sym->type, value)), true);
  cur_state->top().level1.rename(sym);
  value_setst::valuest objects;
  cur_state->value_set.get_value_set(sym, objects);
  for (const expr2tc &object : objects)
    // An integer cast to a pointer has an unknown target, and the joiner
    // reads it back as an integer.
    if (
      !is_unknown2t(object) && !is_invalid2t(object) &&
      !add_pointer_target(to_symbol2t(sym).thename, object, sym->type))
    {
      log_error(
        "--partial-order does not support a thread result that may point to "
        "other than a global or a heap object yet, at {}",
        cur_state->source.pc->location.as_string());
      abort();
    }
  cur_state->level2.get_ident_name(sym);
  target->event(
    cur_state->guard.as_expr(),
    symex_targett::SHARED_WRITE,
    sym,
    cur_state->source);
}

void execution_statet::join_result(const expr2tc &tid, const expr2tc &retval)
{
  expr2tc target_ptr = retval;
  cur_state->rename(target_ptr);
  simplify(target_ptr);
  while (is_typecast2t(target_ptr))
    target_ptr = to_typecast2t(target_ptr).from;
  if (is_constant(target_ptr))
    return;
  // The scope check takes a global pointer's address only for a join.
  const expr2tc stored = is_address_of2t(target_ptr)
                           ? to_address_of2t(target_ptr).ptr_obj
                           : expr2tc();
  const bool shared_pointer = is_symbol2t(stored) &&
                              is_pointer_type(stored->type) &&
                              is_event_object(stored);
  auto &pointers = art1->partial_order_pointers;
  expr2tc value;
  for (unsigned int k = 0; k < threads_state.size(); ++k)
  {
    const bool named = is_constant_int2t(tid)
                         ? to_constant_int2t(tid).value == k
                         : k != active_thread;
    if (!named)
      continue;
    const expr2tc is_k =
      equality2tc(tid, constant_int2tc(tid->type, BigInt(k)));
    guard2tc guard = cur_state->guard;
    guard.add(is_k);
    // Symex runs this thread after its joiner, so a target its end value
    // adds makes the pass stale.
    const expr2tc end = end_value_object(k);
    const irep_idt &name = to_symbol2t(end).thename;
    pointers.read.insert(name);
    const auto targets = pointers.targets.find(name);
    if (targets != pointers.targets.end())
    {
      widen_pointer_value_set(end);
      if (shared_pointer)
        for (const expr2tc &t : targets->second)
          add_target(to_symbol2t(stored).thename, t);
    }
    const expr2tc read = fresh_shared_value(end);
    target->event(
      guard.as_expr(), symex_targett::SHARED_READ, read, cur_state->source);
    value = is_nil_expr(value) ? read : if2tc(read->type, is_k, read, value);
  }
  if (is_nil_expr(value))
    return;
  const type2tc &result_type = to_pointer_type(retval->type).subtype;
  symex_assign(
    code_assign2tc(
      dereference2tc(result_type, retval), typecast2tc(result_type, value)),
    false,
    guard2tc());
}

void execution_statet::return_zero(
  const code_function_call2t &call,
  const expr2tc &failed,
  int error)
{
  if (is_nil_expr(call.ret))
    return;
  expr2tc ret = call.ret;
  dereference(ret, dereferencet::WRITE);
  expr2tc value = gen_zero(ret->type);
  if (!is_nil_expr(failed))
    value = if2tc(
      ret->type, failed, constant_int2tc(ret->type, BigInt(error)), value);
  simplify(value);
  symex_assign(code_assign2tc(ret, value), true, guard2tc());
}

namespace
{
enum class lock_callt
{
  none,
  lock,
  read_lock,
  unlock,
  wait,
  trylock,
  read_trylock
};

lock_callt lock_call(const std::string &name)
{
  if (
    name.starts_with("c:@F@pthread_mutex_lock") ||
    name.starts_with("c:@F@pthread_spin_lock") ||
    name.starts_with("c:@F@pthread_rwlock_wrlock"))
    return lock_callt::lock;
  if (name.starts_with("c:@F@pthread_rwlock_rdlock"))
    return lock_callt::read_lock;
  if (
    name.starts_with("c:@F@pthread_mutex_unlock") ||
    name == "c:@F@pthread_spin_unlock" || name == "c:@F@pthread_rwlock_unlock")
    return lock_callt::unlock;
  // POSIX allows spurious wakeups, and the operational model takes one at
  // will, so a wait is an unlock followed by a lock.
  if (name.starts_with("c:@F@pthread_cond_wait"))
    return lock_callt::wait;
  if (
    name == "c:@F@pthread_mutex_trylock" ||
    name == "c:@F@pthread_spin_trylock" ||
    name == "c:@F@pthread_rwlock_trywrlock")
    return lock_callt::trylock;
  if (name == "c:@F@pthread_rwlock_tryrdlock")
    return lock_callt::read_trylock;
  return lock_callt::none;
}
} // namespace

bool execution_statet::partial_order_mutex(
  const goto_programt::instructiont &instruction)
{
  const code_function_call2t &call = to_code_function_call2t(instruction.code);
  if (!partial_order || !is_symbol2t(call.function))
    return false;
  const std::string &name = to_symbol2t(call.function).thename.as_string();
  const lock_callt kind = lock_call(name);
  if (kind == lock_callt::none)
    return false;

  if (!cur_state->guard.is_false())
  {
    const bool wait = kind == lock_callt::wait;
    const expr2tc &operand = call.operands.at(wait ? 1 : 0);
    auto mutexes = mutex_objects(operand, instruction.location);
    const mutex_kindt owner = mutex_kind(name, operand);
    if (kind == lock_callt::trylock || kind == lock_callt::read_trylock)
      try_lock(call, mutexes, kind == lock_callt::read_trylock, owner);
    else
    {
      expr2tc refused;
      const auto named = mutexes;
      track_owner(mutexes, owner, kind != lock_callt::unlock, refused);
      const bool checked = name == "c:@F@pthread_mutex_unlock_nocheck" ||
                           name == "c:@F@pthread_mutex_unlock_check";
      switch (kind)
      {
      case lock_callt::unlock:
        record_unlocks(mutexes, checked);
        // The model exempts only an error-checking mutex from this check.
        if (checked && !is_false(owner.recursive))
          claim_without_release(named, and2tc(owner.recursive, refused), true);
        return_zero(call, refused, EPERM);
        break;
      case lock_callt::wait:
        record_unlocks(mutexes, false);
        // The model releases the mutex of a wait that is cancelled.
        cancel_point();
        [[fallthrough]];
      default:
        wait_forever_at_lock();
        for (const auto &[cond, mutex] : mutexes)
          lock_event(
            and_guard(cond),
            kind == lock_callt::read_lock ? symex_targett::RDLOCK
                                          : symex_targett::LOCK,
            mutex);
        return_zero(call, refused, EDEADLK);
      }
    }
  }
  cur_state->source.pc++;
  return true;
}

void execution_statet::claim_unlocked_at_destroy(
  const goto_programt::instructiont &instruction)
{
  const code_function_call2t &call = to_code_function_call2t(instruction.code);
  if (
    !is_symbol2t(call.function) ||
    to_symbol2t(call.function).thename != "c:@F@pthread_mutex_destroy_check" ||
    cur_state->guard.is_false())
    return;
  claim_without_release(
    mutex_objects(call.operands.at(0), instruction.location),
    gen_true_expr(),
    false);
}

void execution_statet::claim_without_release(
  const std::vector<std::pair<expr2tc, expr2tc>> &mutexes,
  const expr2tc &when,
  bool held_expected)
{
  // The model's check reads a lock field that LOCK and UNLOCK events leave
  // alone, so the memory model decides it through an UNLOCK event, which
  // happens only if the mutex is not held and so releases nothing.
  for (const auto &[named, mutex] : mutexes)
  {
    expr2tc cond = and2tc(named, when);
    simplify(cond);
    if (is_false(cond))
      continue;
    const expr2tc held = claim_held(cond, held_expected);
    lock_event(
      and2tc(and_guard(cond), not2tc(held)),
      symex_targett::UNLOCK,
      mutex,
      held);
  }
}

execution_statet::mutex_kindt
execution_statet::mutex_kind(const std::string &name, const expr2tc &mutex)
{
  const mutex_kindt plain{gen_false_expr(), gen_false_expr()};
  // The operational model nests a lock only once the program has asked for
  // an owner-tracking kind, and a mutex it never initialised has any kind.
  const symbolt *tracking =
    ns.lookup("c:pthread_lib.c@__ESBMC_mutex_owner_tracking");
  // A program built against glibc's <pthread.h> has another mutex type, so
  // the kind is read as the operational model's own type lays it out.
  const symbolt *model = ns.lookup("c:@F@pthread_mutex_initializer");
  if (!name.starts_with("c:@F@pthread_mutex_") || !tracking || !model)
    return plain;
  expr2tc tracked = typecast2tc(
    get_bool_type(), symbol2tc(tracking->get_type2(), tracking->id));
  cur_state->rename(tracked);
  simplify(tracked);
  if (is_false(tracked))
    return plain;
  const type2tc &pointer = to_code_type(model->get_type2()).arguments.at(0);
  const type2tc type = ns.follow(to_pointer_type(pointer).subtype);
  const std::optional<unsigned int> field =
    struct_union_get_component_number(type, "__kind");
  if (!field)
    return plain;
  expr2tc kind = member2tc(
    to_struct_type(type).members[*field],
    dereference2tc(type, typecast2tc(pointer, mutex)),
    "__kind");
  dereference(kind, dereferencet::READ, true);
  cur_state->rename(kind);
  const auto is_kind = [&](int value) {
    expr2tc is = and2tc(
      tracked, equality2tc(kind, constant_int2tc(kind->type, BigInt(value))));
    simplify(is);
    return is;
  };
  // PTHREAD_MUTEX_RECURSIVE and PTHREAD_MUTEX_ERRORCHECK in pthread.h.
  return {is_kind(1), is_kind(2)};
}

expr2tc execution_statet::track_owner(
  std::vector<std::pair<expr2tc, expr2tc>> &mutexes,
  const mutex_kindt &owner,
  bool lock,
  expr2tc &refused,
  const expr2tc &taken)
{
  expr2tc nests = gen_false_expr();
  refused = gen_false_expr();
  if (is_false(owner.recursive) && is_false(owner.errorcheck))
    return nests;
  const type2tc type = get_uint32_type();
  const expr2tc zero = gen_zero(type);
  const expr2tc one = constant_int2tc(type, BigInt(1));
  for (auto &[cond, mutex] : mutexes)
  {
    // Two offsets that are not constants may name one mutex of a heap object,
    // so the object's depths are one array, indexed by offset.
    const bool heap = is_index2t(mutex);
    expr2tc &depths = lock_depths[{
      active_thread, heap ? to_index2t(mutex).source_value : mutex}];
    if (is_nil_expr(depths))
      depths =
        heap ? constant_array_of2tc(array_type2tc(type, expr2tc(), true), zero)
             : zero;
    expr2tc depth =
      heap ? index2tc(type, depths, to_index2t(mutex).index) : depths;
    simplify(depth);
    expr2tc nested =
      and2tc(owner.recursive, greaterthan2tc(depth, lock ? zero : one));
    simplify(nested);
    // An error-checking mutex refuses a lock by its owner with EDEADLK, and
    // either kind refuses an unlock by any other thread with EPERM.
    expr2tc refuses =
      lock
        ? and2tc(owner.errorcheck, greaterthan2tc(depth, zero))
        : and2tc(
            or2tc(owner.errorcheck, owner.recursive), equality2tc(depth, zero));
    simplify(refuses);
    const expr2tc outer = !lock                ? zero
                          : is_nil_expr(taken) ? one
                                               : if2tc(type, taken, one, depth);
    const expr2tc next = if2tc(
      type,
      nested,
      lock ? add2tc(type, depth, one) : sub2tc(type, depth, one),
      if2tc(type, refuses, depth, outer));
    expr2tc value = if2tc(type, and_guard(cond), next, depth);
    if (heap)
      value = with2tc(depths->type, depths, to_index2t(mutex).index, value);
    simplify(value);
    depths = is_constant_expr(value) ? value : name_here(value);
    nests = or2tc(nests, and2tc(cond, nested));
    refused = or2tc(refused, and2tc(cond, refuses));
    cond = and2tc(cond, not2tc(or2tc(nested, refuses)));
    simplify(cond);
  }
  return nests;
}

void execution_statet::record_unlocks(
  const std::vector<std::pair<expr2tc, expr2tc>> &mutexes,
  bool checked)
{
  for (const auto &[cond, mutex] : mutexes)
    lock_event(
      and_guard(cond),
      symex_targett::UNLOCK,
      mutex,
      checked ? claim_held(cond) : expr2tc());
}

expr2tc execution_statet::claim_held(const expr2tc &cond, bool held_expected)
{
  expr2tc held = symbol2tc(
    get_bool_type(), "__ESBMC_po_held$" + std::to_string(held_claims++));
  // An L2 name, which claim() leaves as it is.
  cur_state->rename(held);
  const expr2tc expected = held_expected ? held : not2tc(held);
  claim(
    is_true(cond) ? expected : implies2tc(cond, expected),
    held_expected ? "must hold lock upon unlock"
                  : "attempt to destroy a locked mutex");
  return held;
}

expr2tc execution_statet::name_here(const expr2tc &value)
{
  // The memory model's constraints come first in the equation, and a
  // pointer cast from an integer converted there may not yet name the
  // objects allocated before this step.
  expr2tc name = symbol2tc(
    value->type, "__ESBMC_po_value$" + std::to_string(named_values++));
  // An L2 name, which no phi function sees.
  cur_state->rename(name);
  target->assignment(
    gen_true_expr(),
    name,
    name,
    value,
    value,
    cur_state->source,
    cur_state->gen_stack_trace(),
    true,
    0,
    expr2tc());
  return name;
}

expr2tc execution_statet::and_guard(const expr2tc &cond) const
{
  const expr2tc guard = cur_state->guard.as_expr();
  return is_true(cond) ? guard : and2tc(guard, cond);
}

bool execution_statet::mutex_parts(
  const expr2tc &obj,
  const expr2tc &cond,
  std::vector<std::pair<expr2tc, expr2tc>> &parts) const
{
  // A local mutex is named by its level-1 instance, as a shared local is.
  const auto part = [&obj](const expr2tc &whole, const std::string &suffix) {
    const symbol2t &s = to_symbol2t(whole);
    return symbol2tc(
      obj->type,
      s.thename.as_string() + suffix,
      s.rlevel,
      s.level1_num,
      0,
      s.thread_num,
      0);
  };
  if (is_symbol2t(obj))
  {
    const irep_idt &name = to_symbol2t(obj).thename;
    parts.emplace_back(
      cond,
      is_partial_order_global(ns, name) ? symbol2tc(obj->type, name)
                                        : part(obj, ""));
    return true;
  }
  if (is_member2t(obj))
  {
    const member2t &field = to_member2t(obj);
    std::vector<std::pair<expr2tc, expr2tc>> structs;
    if (!mutex_parts(field.source_value, cond, structs))
      return false;
    for (const auto &[struct_cond, s] : structs)
      parts.emplace_back(struct_cond, part(s, "." + field.member.as_string()));
    return true;
  }
  if (!is_index2t(obj) || !is_array_type(to_index2t(obj).source_value->type))
    return false;
  const index2t &index = to_index2t(obj);
  const expr2tc &size = to_array_type(index.source_value->type).array_size;
  std::vector<std::pair<expr2tc, expr2tc>> arrays;
  if (
    is_nil_expr(size) || !is_constant_int2t(size) ||
    !mutex_parts(index.source_value, cond, arrays))
    return false;
  for (const auto &[array_cond, array] : arrays)
  {
    const auto element = [&](const BigInt &i) {
      return part(array, "[" + integer2string(i) + "]");
    };
    if (is_constant_int2t(index.index))
    {
      parts.emplace_back(
        array_cond, element(to_constant_int2t(index.index).value));
      continue;
    }
    for (BigInt i = 0; i < to_constant_int2t(size).value; ++i)
    {
      const expr2tc is_i =
        equality2tc(index.index, constant_int2tc(index.index->type, i));
      parts.emplace_back(
        is_true(array_cond) ? is_i : and2tc(array_cond, is_i), element(i));
    }
  }
  return true;
}

bool execution_statet::heap_mutex_parts(
  const expr2tc &mutex,
  std::vector<std::pair<expr2tc, expr2tc>> &parts)
{
  // The solver cannot take the address of a dereference, as in &ms[i] or
  // &s->m, so the pointer is rebuilt as the dereferenced one plus the byte
  // offset of the part.
  expr2tc pointer = mutex;
  if (is_address_of2t(mutex))
  {
    const expr2tc &part = to_address_of2t(mutex).ptr_obj;
    expr2tc base = part;
    while (is_member2t(base) || is_index2t(base))
      base = is_member2t(base) ? to_member2t(base).source_value
                               : to_index2t(base).source_value;
    if (is_dereference2t(base))
    {
      const type2tc bytes = pointer_type2tc(get_uint8_type());
      pointer = typecast2tc(
        mutex->type,
        add2tc(
          bytes,
          typecast2tc(bytes, to_dereference2t(base).value),
          typecast2tc(
            get_int_type(config.ansi_c.address_width),
            compute_pointer_offset(part, &ns))));
      simplify(pointer);
    }
  }
  expr2tc ptr = pointer;
  cur_state->top().level1.rename(ptr);
  value_setst::valuest objects;
  cur_state->value_set.get_value_set(ptr, objects);
  const type2tc &type = to_pointer_type(mutex->type).subtype;
  const type2tc offset_type = get_int_type(config.ansi_c.address_width);
  for (const expr2tc &object : objects)
  {
    if (!is_object_descriptor2t(object))
      return false;
    const object_descriptor2t &d = to_object_descriptor2t(object);
    if (is_null_object2t(d.object))
      continue;
    if (!is_heap_symbol(d.object))
      return false;
    const irep_idt &heap = to_symbol2t(d.object).thename;
    const expr2tc base = symbol2tc(d.object->type, heap);
    expr2tc cond = same_object2tc(pointer, address_of2tc(base->type, base));
    expr2tc offset = pointer_offset2tc(offset_type, pointer);
    if (is_constant_int2t(d.offset))
    {
      offset = typecast2tc(offset_type, d.offset);
      cond = and2tc(
        cond, equality2tc(pointer_offset2tc(offset_type, pointer), offset));
    }
    cur_state->rename(cond);
    simplify(cond);
    simplify(offset);
    if (!is_constant_int2t(offset))
    {
      cur_state->rename(offset);
      offset = name_here(offset);
    }
    const expr2tc mutexes =
      symbol2tc(array_type2tc(type, expr2tc(), true), id2string(heap) + "@");
    parts.emplace_back(cond, index2tc(type, mutexes, offset));
  }
  return !parts.empty();
}

void execution_statet::lock_event(
  const expr2tc &guard,
  symex_targett::step_typet type,
  const expr2tc &mutex,
  const expr2tc &held)
{
  if (!is_index2t(mutex))
  {
    target->event(guard, type, mutex, cur_state->source, held);
    return;
  }
  // A heap object's mutexes share one name, and the memory model tells them
  // apart by offset, which need not be a constant.
  const index2t &element = to_index2t(mutex);
  target->event(
    guard,
    type,
    symbol2tc(mutex->type, to_symbol2t(element.source_value).thename),
    cur_state->source,
    held,
    element.index);
}

bool execution_statet::mutex_targets(
  const expr2tc &obj,
  const expr2tc &cond,
  std::vector<std::pair<expr2tc, expr2tc>> &parts) const
{
  if (!is_if2t(obj))
    return mutex_parts(obj, cond, parts);
  const if2t &choice = to_if2t(obj);
  expr2tc taken = choice.cond;
  cur_state->rename(taken);
  expr2tc other = and2tc(cond, not2tc(taken));
  taken = and2tc(cond, taken);
  simplify(taken);
  simplify(other);
  return mutex_targets(choice.true_value, taken, parts) &&
         mutex_targets(choice.false_value, other, parts);
}

std::vector<std::pair<expr2tc, expr2tc>>
execution_statet::mutex_objects(expr2tc mutex, const locationt &location)
{
  // A pointer to a mutex is one lock object per target its dereference
  // chooses, under the condition that the pointer names it.
  expr2tc obj = is_address_of2t(mutex)
                  ? to_address_of2t(mutex).ptr_obj
                  : dereference2tc(to_pointer_type(mutex->type).subtype, mutex);
  if (has_dereference(obj))
    dereference(obj, dereferencet::READ);
  expr2tc address = address_of2tc(obj->type, obj);
  cur_state->rename(address);
  simplify(address);
  std::vector<std::pair<expr2tc, expr2tc>> objects;
  if (
    is_address_of2t(address) &&
    mutex_targets(to_address_of2t(address).ptr_obj, gen_true_expr(), objects))
    return objects;
  objects.clear();
  if (!heap_mutex_parts(mutex, objects))
  {
    log_error(
      "--partial-order needs a mutex that is a variable or a pointer to "
      "variables, at {}",
      location.as_string());
    abort();
  }
  return objects;
}

void execution_statet::try_lock(
  const code_function_call2t &call,
  std::vector<std::pair<expr2tc, expr2tc>> mutexes,
  bool read,
  const mutex_kindt &owner)
{
  expr2tc taken = symbol2tc(
    get_bool_type(), "__ESBMC_po_trylock$" + std::to_string(try_locks++));
  // An L2 name, which renaming the assignment below leaves as it is.
  cur_state->rename(taken);
  expr2tc refused;
  const expr2tc nests = track_owner(mutexes, owner, true, refused, taken);
  for (const auto &[cond, mutex] : mutexes)
  {
    lock_event(
      and2tc(and_guard(cond), taken),
      read ? symex_targett::RDLOCK : symex_targett::LOCK,
      mutex);
    lock_event(
      and2tc(and_guard(cond), not2tc(taken)),
      read ? symex_targett::RDBUSY : symex_targett::BUSY,
      mutex);
  }
  if (is_nil_expr(call.ret))
    return;
  expr2tc ret = call.ret;
  dereference(ret, dereferencet::WRITE);
  // EBUSY in the <errno.h> of Linux, macOS and the BSDs.
  const expr2tc busy = constant_int2tc(ret->type, BigInt(16));
  symex_assign(
    code_assign2tc(
      ret,
      if2tc(
        ret->type,
        or2tc(nests, and2tc(taken, not2tc(refused))),
        gen_zero(ret->type),
        busy)),
    true,
    guard2tc());
}

void execution_statet::wait_forever_at_lock()
{
  // --deadlock-check orders the lock itself and reports a wait that never ends.
  if (options.get_bool_option("deadlock-check"))
    return;
  const expr2tc waits = symbol2tc(
    get_bool_type(), "__ESBMC_po_waits$" + std::to_string(lock_waits++));
  if (halt_thread_at_bound(waits))
    cur_state->guard.add(not2tc(waits));
}

bool execution_statet::partial_order_join(
  const goto_programt::instructiont &instruction)
{
  if (!partial_order || !is_join_call(instruction))
    return false;
  const code_function_call2t &call = to_code_function_call2t(instruction.code);

  cancel_point();
  if (!cur_state->guard.is_false())
  {
    expr2tc tid = call.operands.at(0);
    dereference(tid, dereferencet::READ);
    cur_state->rename(tid);
    simplify(tid);
    if (!is_constant_int2t(tid))
      tid = name_here(tid);
    // A symbolic id may name a thread that a later thread spawns, so the
    // memory model matches it against the threads once all have run.
    record_thread_event(
      symex_targett::JOIN,
      is_constant_int2t(tid)
        ? constant_int2tc(get_uint32_type(), to_constant_int2t(tid).value)
        : tid);
    join_result(tid, call.operands.at(1));
    return_zero(call);
  }
  cur_state->source.pc++;
  return true;
}

void execution_statet::analyze_args(const expr2tc &expr)
{
  if (threads_state.size() >= thread_cswitch_threshold)
    analyze_read(expr);
}

expr2tc execution_statet::resolve_pointer_target(
  const namespacet &ns,
  const expr2tc &ptr,
  bool &to_global,
  bool through_deref,
  std::vector<expr2tc> *all_shared)
{
  expr2tc tmp = ptr;
  /* Rename it so that it can be dereferenced in current state */
  cur_state->rename(tmp);
  /* Both call sites check the operand is a pointer, so this is a precondition
   * rather than a case to handle: a guard here would be dead instrumentation.
   */
  SYMEX_INVARIANT(
    is_pointer_type(tmp->type), "resolving a non-pointer operand");

  /* Collect all the objects pointed to by the pointer */
  expr2tc deref = dereference2tc(to_pointer_type(tmp->type).subtype, tmp);
  value_setst::valuest dest;
  cur_state->value_set.get_reference_set(deref, dest);

  expr2tc found, first_shared;
  for (const auto &obj : dest)
  {
    if (
      !is_object_descriptor2t(obj) ||
      !is_symbol2t(to_object_descriptor2t(obj).object))
      continue;

    const std::string &n =
      to_symbol2t(to_object_descriptor2t(obj).object).thename.as_string();
    const symbolt *s = ns.lookup(n);
    if (!s)
      continue;
    if (is_esbmc_internal_symbol(n))
      continue;

    const bool shared = through_deref
                          ? art1->is_shared_storage(*s)
                          : reachability_treet::has_shared_lifetime(*s);
    found = to_object_descriptor2t(obj).object;
    /* Distinguish the elements of a lock array. Both `&m[0]` and `&m[1]`
     * resolve to the base symbol `m`, which makes MPOR treat every lock in the
     * array as one object, so two threads holding different locks never come
     * out independent -- 6.8x the interleavings of the same program written
     * with scalar mutexes (#6480). Refine only a constant offset on a lock
     * array; an unknown offset keeps the whole-array key, and
     * mpor_keys_may_alias pairs the refined and unrefined forms. */
    const expr2tc &off = to_object_descriptor2t(obj).offset;
    if (is_constant_int2t(off) && is_lock_array(found))
    {
      /* The descriptor carries a byte offset; the key is an element index so
       * that it matches the one a direct `m[i]` access builds. */
      BigInt esize = type_byte_size(to_array_type(found->type).subtype, &ns);
      if (esize > 0)
        found =
          mpor_lock_array_key(found, to_constant_int2t(off).value / esize);
    }
    if (!shared)
      continue;
    if (is_nil_expr(first_shared))
      first_shared = found;
    /* A pointer may reach several shared objects; keying it by one of them
     * lets MPOR call it independent of an access to another. */
    if (!all_shared)
      break;
    all_shared->push_back(found);
  }
  to_global = !is_nil_expr(first_shared);
  return to_global ? first_shared : found;
}

void execution_statet::record_access_key(
  const expr2tc &key,
  std::set<expr2tc> &globals_list,
  access_kindt kind)
{
  // Read-only-global filter: a READ of a global that is never written
  // anywhere in the program cannot participate in a data race, so it
  // must not trigger a cswitch. WRITE accesses are never filtered --
  // a write on its own establishes the "may be written" fact for the
  // other side of any future read/write conflict.
  if (art1->readonly_global_opt && kind == access_kindt::READ)
  {
    expr2tc orig = key;
    get_active_state().get_original_name(orig);
    if (is_symbol2t(orig))
    {
      const irep_idt &resolved_name = to_symbol2t(orig).thename;
      if (!art1->may_be_written(resolved_name))
        return;
    }
  }

  expr2tc p = key;
  std::list<unsigned int> threadId_list;
  auto it_find = art1->vars_map.find(p);

  // the expression was accessed in another interleaving
  if (it_find != art1->vars_map.end())
  {
    threadId_list = it_find->second;
    if (
      std::find(threadId_list.begin(), threadId_list.end(), active_thread) ==
      threadId_list.end())
    {
      it_find->second.push_back(active_thread);
    }

    std::list<unsigned int>::iterator it_list;
    for (it_list = threadId_list.begin(); it_list != threadId_list.end();
         ++it_list)
    {
      // find if some thread access the same expression
      if (*it_list != active_thread)
      {
        globals_list.insert(p);
        art1->is_global.insert(p);
      }
      // expression was not accessed by other thread
      else
      {
        auto its_global = art1->is_global.find(p);
        // expression was defined as global in another interleaving
        if (its_global != art1->is_global.end())
          globals_list.insert(p);
      }
    }
    // first access of expression
  }
  else
  {
    auto its_global = art1->is_global.find(p);
    if (its_global != art1->is_global.end())
      globals_list.insert(p);
    else
    {
      threadId_list.push_back(active_thread);
      art1->vars_map.insert(
        std::pair<expr2tc, std::list<unsigned int>>(p, threadId_list));
      globals_list.insert(p);
      art1->is_global.insert(p);
    }
  }
}

/* A dereference through a pointer that is not spelled as a bare symbol -- held
 * in a struct member, array element or union -- never reaches the symbol
 * resolution in get_expr_globals, which is gated on `is_symbol2t`. Its operand
 * walk would then record the *aggregate*, so a thread reaching the same target
 * directly keys on something else and MPOR calls the two transitions
 * independent (R29, the aggregate-held counterpart of #6539). Record the target
 * as well; the walk still runs, and recording both keys only makes MPOR more
 * conservative. */
void execution_statet::record_aggregate_held_target(
  const namespacet &ns,
  const expr2tc &expr,
  std::set<expr2tc> &globals_list,
  access_kindt kind)
{
  if (!is_dereference2t(expr))
    return;

  const expr2tc &ptr = to_dereference2t(expr).value;
  if (is_symbol2t(ptr) || !is_pointer_type(ptr->type))
    return;

  bool to_global = false;
  std::vector<expr2tc> targets;
  resolve_pointer_target(ns, ptr, to_global, true, &targets);
  for (expr2tc target : targets)
  {
    cur_state->top().level1.rename(target);
    record_access_key(target, globals_list, kind);
  }
}

void execution_statet::get_expr_globals(
  const namespacet &ns,
  const expr2tc &expr,
  std::set<expr2tc> &globals_list,
  access_kindt kind,
  bool under_deref)
{
  if (options.get_bool_option("data-races-check-only"))
    return;

  if (is_nil_expr(expr))
    return;

  if (
    is_address_of2t(expr) || is_valid_object2t(expr) || is_dynamic_size2t(expr))
  {
    return;
  }
  if (is_symbol2t(expr))
  {
    expr2tc newexpr = expr;
    get_active_state().get_original_name(newexpr);
    const std::string &name = to_symbol2t(newexpr).thename.as_string();

    if (
      name == "goto_symex::guard!" +
                i2string(get_active_state().top().level1.thread_id))
      return;

    const symbolt *symbol = ns.lookup(name);
    if (!symbol)
      return;

    // Resolve pointer parameters/locals BEFORE applying the internal-name
    // filter. The pointer variable itself may live in pthread_lib (e.g. the
    // `mutex` parameter of pthread_mutex_lock) and so match the filter, yet
    // still point to a user global whose access must be recorded as an MPOR
    // dependency.
    expr2tc p = expr;
    bool point_to_global = false;
    std::vector<expr2tc> deeper_targets;
    if (
      is_pointer_type(migrate_symbol_type(*symbol)) &&
      symbol->name != "invalid_object")
    {
      std::vector<expr2tc> others;
      p =
        resolve_pointer_target(ns, expr, point_to_global, under_deref, &others);
      if (is_nil_expr(p))
        p = expr;
      for (const expr2tc &other : others)
        if (other != p)
          deeper_targets.push_back(other);

      // Follow the rest of the chain. Resolving a single level records the
      // *intermediate* pointer for an access spelled `*(*pp)`, so a thread
      // reaching the same object directly keys on something else and MPOR
      // calls the two transitions independent (#6539). Every object along the
      // way is recorded, not just the last: stopping at the first shared one
      // would not reach the target, and skipping to the target would lose a
      // shared intermediate. The visited set bounds a pointer cycle.
      std::set<std::string> seen;
      expr2tc cursor = p;
      while (is_symbol2t(cursor) && is_pointer_type(cursor->type) &&
             seen.insert(to_symbol2t(cursor).thename.as_string()).second)
      {
        bool deeper_is_global = false;
        std::vector<expr2tc> shared_next;
        expr2tc next = resolve_pointer_target(
          ns, cursor, deeper_is_global, under_deref, &shared_next);
        if (is_nil_expr(next))
          break;
        if (deeper_is_global)
        {
          deeper_targets.insert(
            deeper_targets.end(), shared_next.begin(), shared_next.end());
          point_to_global = true;
        }
        cursor = next;
      }
    }

    // Drop the pointer symbol itself if it is an internal pthread_lib name,
    // unless we've resolved it to a user global above.
    if (is_esbmc_internal_symbol(name) && !point_to_global)
      return;

    // Rename to level1 to avoid shared varible mismatch in mpor.
    cur_state->top().level1.rename(p);
    // Python module-level globals carry static_lifetime=false (their
    // symbol.value field doubles as a const-prop snapshot in the Python
    // frontend), but the frontend marks them with file_local=false to
    // signal "shared module state". Recognise them here so symex inserts
    // interleaving points at their reads/writes, matching the
    // race-eligible bypass added to rw_set.cpp.
    //
    // Necessary but not sufficient on its own: the scheduler-side DFS /
    // MPOR limiters tracked in #4584 also need to be loosened before
    // assertion-based race tests like increment_race flip to FAILED.
    const bool python_global = symbol->mode == "Python" && !symbol->file_local;
    if (art1->is_shared_storage(*symbol) || point_to_global || python_global)
      record_access_key(p, globals_list, kind);

    // The access also reads or writes the pointer, whatever it points to: a
    // thread that redirects a shared pointer conflicts with one that reads it.
    if (art1->is_shared_storage(*symbol) && !is_esbmc_internal_symbol(name))
    {
      expr2tc pointer = expr;
      cur_state->top().level1.rename(pointer);
      if (pointer != p)
        record_access_key(pointer, globals_list, kind);
    }

    // Objects further along the chain are shared on their own merit, so they
    // are recorded whether or not the pointer that reached them qualifies:
    // `int *lp = &g; int **lpp = &lp;` has no shared symbol until `g` (#6539).
    for (expr2tc deeper : deeper_targets)
    {
      cur_state->top().level1.rename(deeper);
      record_access_key(deeper, globals_list, kind);
    }
    return;
  }

  record_aggregate_held_target(ns, expr, globals_list, kind);

  /* A direct `m[i]` on a lock array: record the element. Falling through to
   * the operand walk below would reach the bare array symbol and record the
   * whole array, which re-conflates the elements the pointer path above took
   * care to separate (#6480). */
  if (is_index2t(expr))
  {
    const index2t &idx = to_index2t(expr);
    if (is_symbol2t(idx.source_value) && is_lock_array(idx.source_value))
    {
      expr2tc src = idx.source_value;
      get_active_state().get_original_name(src);
      const symbolt *s = ns.lookup(to_symbol2t(src).thename);
      expr2tc i = idx.index;
      cur_state->rename(i);
      simplify(i);
      if (s && art1->is_shared_storage(*s) && is_constant_int2t(i))
      {
        src = idx.source_value;
        cur_state->top().level1.rename(src);
        globals_list.insert(
          mpor_lock_array_key(src, to_constant_int2t(i).value));
        return;
      }
    }
  }

  under_deref = under_deref || is_dereference2t(expr);
  expr->foreach_operand(
    [this, &globals_list, &ns, kind, under_deref](const expr2tc &e) {
      get_expr_globals(ns, e, globals_list, kind, under_deref);
    });
}

// Rules given on page 13 of MPOR paper, although they don't appear to
// distinguish which thread is which correctly. Essentially, check that the
// write(s) of the previous transition (l) don't intersect with this
// transitions (j) reads or writes; and that the previous transitions reads
// don't intersect with this transitions write(s).
static bool mpor_transitions_conflict(
  const std::set<expr2tc> &reads_j,
  const std::set<expr2tc> &writes_j,
  const std::set<expr2tc> &reads_l,
  const std::set<expr2tc> &writes_l)
{
  // Double write intersection
  for (const expr2tc &it : writes_j)
    if (mpor_set_conflicts(writes_l, it))
      return true;

  // This read what that wrote intersection
  for (const expr2tc &it : reads_j)
    if (mpor_set_conflicts(writes_l, it))
      return true;

  // We wrote what that reads intersection
  for (const expr2tc &it : writes_j)
    if (mpor_set_conflicts(reads_l, it))
      return true;

  // No check for read-read intersection, it doesn't affect anything
  return false;
}

bool execution_statet::check_mpor_dependency(
  unsigned int j,
  const transition_footprintt &fp) const
{
  assert(j < threads_state.size());
  return mpor_transitions_conflict(
    thread_last_reads[j], thread_last_writes[j], fp.reads, fp.writes);
}

bool execution_statet::check_mpor_dependency(unsigned int j, unsigned int l)
  const
{
  assert(j < threads_state.size());
  assert(l < threads_state.size());
  return mpor_transitions_conflict(
    thread_last_reads[j],
    thread_last_writes[j],
    thread_last_reads[l],
    thread_last_writes[l]);
}

/// The inductive step of A6.4: every 1 in the chain points forward in run
/// order. Only the active thread's row and column change meaning when it takes
/// a transition -- every other entry keeps both its endpoints -- so checking
/// those two is checking the step.
static void check_chain_points_forward(
  const std::vector<std::vector<int>> &chain,
  const std::vector<unsigned int> &last_transition,
  unsigned int active_thread,
  unsigned int j)
{
  // The column covers the res == 0 path, which keeps a 1 recorded against an
  // older transition of the active thread; the row covers the active-row reset,
  // without which the chain would claim a dependency leaving the newest
  // transition in the run.
  SYMEX_INVARIANT(
    chain[j][active_thread] != 1 ||
      last_transition[j] < last_transition[active_thread],
    "MPOR dependency chain runs backwards in time");
  SYMEX_INVARIANT(
    chain[active_thread][j] != 1 ||
      last_transition[active_thread] < last_transition[j],
    "MPOR dependency chain leaves the newest transition");
}

void execution_statet::calculate_mpor_constraints()
{
  // Primary bit of MPOR logic - to be executed at the end of a transition to
  // update dependency tracking and such like.

  // MPOR paper, page 12, create new dependency chain record for this time step.

  // 2D Vector of relations, T x T, i.e. threads on each axis:
  //    -1 signifies that no relation exists.
  //    0 that the thread hasn't run yet.
  //    1 that there is a dependency between these threads.
  //
  //  dependency_chain contains the state from the previous transition taken;
  //  here we update it to reflect the latest transition, and make a decision
  //  about progress later.
  std::vector<std::vector<int>> new_dep_chain = dependency_chain;

  // The transition just taken is the newest in the run.
  thread_last_transition[active_thread] = ++transition_ordinal;

  // Start new dependency chain for this thread. Default to there being no
  // relation.
  for (unsigned int i = 0; i < new_dep_chain.size(); i++)
    new_dep_chain[active_thread][i] = -1;

  // This thread depends on this thread.
  new_dep_chain[active_thread][active_thread] = 1;

  // Mark un-run threads as continuing to be un-run. Otherwise, look for a
  // dependency chain from each thread to the run thread.
  for (unsigned int j = 0; j < new_dep_chain.size(); j++)
  {
    if (j == active_thread)
      continue;

    // The diagonal is what the un-run test below reads, and it is only a
    // "has this thread run" flag because nothing else ever writes it.
    SYMEX_INVARIANT(
      (dependency_chain[j][j] == 1) == (thread_last_transition[j] != 0),
      "MPOR chain diagonal disagrees with whether the thread has run");

    // MPOR's rule is DCjj(k) == 0 -- "Tj has not run" -- not DCji(k) == 0. The
    // two differ for a thread created after Tj last ran: its column is padded
    // with 0, so testing it would skip the dependency below and drop the chain
    // onto the new thread's first transition (A6.4).
    if (dependency_chain[j][j] == 0)
    {
      // This thread hasn't been run; continue not having been run.
      new_dep_chain[j][active_thread] = 0;
    }
    else
    {
      // This is where the beef is. If there is any other thread (including
      // the active thread) that we depend on, that depends on the active
      // thread, then record a dependency.
      // A direct dependency occurs when l = j, as DCjj always = 1, and DEPji
      // is true.
      int res = 0;

      for (unsigned int l = 0; l < new_dep_chain.size(); l++)
      {
        if (dependency_chain[j][l] != 1)
          continue; // No dependency relation here

        // Now check for variable dependency.
        if (!check_mpor_dependency(active_thread, l))
          continue;

        res = 1;
        break;
      }

      // Don't overwrite if no match
      if (res != 0)
        new_dep_chain[j][active_thread] = res;
    }

    check_chain_points_forward(
      new_dep_chain, thread_last_transition, active_thread, j);
  }

  // For /all other relations/, just propagate the dependency it already has.
  // Achieved by initial duplication of dependency_chain.

  // Voila, new dependency chain.

  // Calculate whether or not the transition we just took, in active_thread,
  // was in fact schedulable. We can't tell whether or not a transition is
  // allowed in advance because we don't know what it is. So instead, check
  // whether or not a transition /would/ have been allowed, once we've taken
  // it.
  bool can_run = true;
  for (unsigned int j = active_thread + 1; j < threads_state.size(); j++)
  {
    if (new_dep_chain[j][active_thread] != -1)
      // Either no higher threads have been run, or a dependency relation in
      // a higher thread justifies our out-of-order execution.
      continue;

    // Search for a dependency chain in a lower thread that links us back to
    // a higher thread, justifying this order.
    bool dep_exists = false;
    for (unsigned int l = 0; l < active_thread; l++)
    {
      if (dependency_chain[j][l] == 1)
        dep_exists = true;
    }

    if (!dep_exists)
    {
      can_run = false;
      break;
    }
  }

  mpor_says_no = !can_run;

  dependency_chain = new_dep_chain;
}

bool execution_statet::has_cswitch_point_occured() const
{
  // Context switches can occur due to being forced, or by global state access

  if (cswitch_forced)
    return true;

  // Mutex / condition-var / rwlock / barrier / spinlock accesses should
  // contribute to MPOR dependency tracking (so lock/unlock pairs create
  // dependency chains between threads), but must not by themselves force
  // a context switch point here — they already drive scheduling through
  // the pthread library's explicit switch mechanisms, and treating every
  // lock access as a cswitch point blows up the DFS width.
  auto any_non_sync = [&](const std::set<expr2tc> &s) {
    for (const auto &e : s)
      if (!is_pthread_sync_type(e->type))
        return true;
    return false;
  };

  if (
    any_non_sync(thread_last_reads[active_thread]) ||
    any_non_sync(thread_last_writes[active_thread]))
    return true;
  return false;
}

bool execution_statet::can_execution_continue() const
{
  if (threads_state[active_thread].thread_ended)
    return false;

  if (threads_state[active_thread].call_stack.empty())
    return false;

  return true;
}

std::size_t execution_statet::generate_hash() const
{
  auto l2 = std::dynamic_pointer_cast<state_hashing_level2t>(state_level2);
  assert(l2 != nullptr);

  // State fingerprint for interleaving dedup: combine the L2 value hash with
  // each thread's program-counter location. A size_t structural hash (the
  // same family irep2 uses for hash-consing) replaces the former Boost SHA-1;
  // a collision only over-prunes interleavings, the same risk class crc()
  // already carries tool-wide.
  //
  // The return continuation is part of the fingerprint because a pc does not
  // identify it: one function reached from two call sites stands at one pc with
  // one set of L0 values, and returns to different places. Depth alone does not
  // separate those -- two calls from the same caller sit at equal depth -- so
  // each frame's calling location is mixed in. Without it a bug reachable only
  // past the later state is pruned away in silence.
  //
  // The active thread is part of it for the same reason: equal pcs and equal
  // values still leave two states scheduling differently, because MPOR's
  // dependency chain and decide_ileave_direction's scan both key off which
  // thread just ran. Omitting it collided such pairs, and
  // post_hash_collision_cleanup marks every switch from the survivor explored,
  // so the violating schedule was never generated (#6831).
  std::size_t h = l2->generate_l2_state_hash();
  esbmct::hash_combine(h, active_thread);
  for (const auto &it : threads_state)
  {
    esbmct::hash_combine(h, it.source.pc->location_number);
    // Frame 0 is the thread's entry, whose calling_location is its own
    // end_of_function (goto_symex_statet::initialize): past-the-end, so its
    // location_number is whatever memory follows the list.
    for (std::size_t i = 1; i < it.call_stack.size(); ++i)
      esbmct::hash_combine(
        h, it.call_stack[i].calling_location.pc->location_number);
  }

  return h;
}

std::size_t execution_statet::update_hash_for_assignment(const expr2tc &rhs)
{
  // irep2's cached structural hash (crc) — an atomic size_t on the node,
  // populated by hash-consing — replaces the former per-assignment SHA-1
  // walk of the whole RHS tree, which dominated the --state-hashing path.
  return rhs->crc();
}

void execution_statet::print_stack_traces(unsigned int indent) const
{
  std::vector<goto_symex_statet>::const_iterator it;
  std::string spaces = std::string("");
  unsigned int i;

  for (i = 0; i < indent; i++)
    spaces += " ";

  i = 0;
  for (it = threads_state.begin(); it != threads_state.end(); ++it)
  {
    std::ostringstream oss;
    oss << spaces << "Thread " << i++ << ":" << "\n";
    it->print_stack_trace(indent + 2, oss);
    oss << "\n";
    log_status("{}", oss.str());
  }
}

void execution_statet::switch_to_monitor()
{
  if (threads_state[monitor_tid].thread_ended)
  {
    // Warn at most once per process: the message is informational and not
    // tied to which execution_statet noticed the ended monitor.
    static bool warned = false;
    if (!warned)
    {
      log_error(
        "Switching to ended monitor; you need to increase its "
        "context or prefix bound");
      warned = true;
    }

    return;
  }

  assert(tid_is_set && "Must set monitor thread before switching to monitor\n");
  assert(
    !mon_from_tid && "Switching to monitor without having switched away\n");

  monitor_from_tid = active_thread;
  mon_from_tid = true;

  if (monitor_tid != get_active_state_number())
  {
    // Bypass switch_to_thread: a monitor switch must not be followed by
    // update_after_switch_point/execute_guard, and must adopt the source
    // thread's guard instead.
    last_active_thread = active_thread;
    active_thread = monitor_tid;
    cur_state = &threads_state[active_thread];
    cur_state->guard = threads_state[last_active_thread].guard;
  }
  else
  {
    assert(0 && "Switching to monitor thread from self\n");
  }
}

void execution_statet::switch_away_from_monitor()
{
  // Occurs when we rerun the automata to discover whether or not the property
  // has been violated or not.
  if (threads_state[monitor_tid].thread_ended)
    return;

  assert(tid_is_set && "Must set monitor thread before switching from mon\n");
  assert(mon_from_tid && "Switching from monitor without switching to\n");

  assert(
    monitor_tid == active_thread &&
    "Must call switch_from_monitor from monitor thread\n");

  // Bypass switch_to_thread: a monitor switch must not be followed by
  // update_after_switch_point/execute_guard, and must adopt the monitor
  // thread's guard instead.
  last_active_thread = active_thread;
  active_thread = monitor_from_tid;
  cur_state = &threads_state[active_thread];

  cur_state->guard = threads_state[monitor_tid].guard;

  mon_from_tid = false;
}

void execution_statet::kill_monitor_thread()
{
  assert(
    monitor_tid != active_thread &&
    "You cannot kill monitor thread _from_ the monitor thread\n");

  threads_state[monitor_tid].thread_ended = true;
}

execution_statet::ex_state_level2t::ex_state_level2t(execution_statet &ref)
  : owner(&ref)
{
}

std::shared_ptr<renaming::level2t>
execution_statet::ex_state_level2t::clone() const
{
  return std::shared_ptr<ex_state_level2t>(new ex_state_level2t(*this));
}

void execution_statet::ex_state_level2t::rename(
  expr2tc &lhs_sym,
  unsigned count)
{
  renaming::level2t::coveredinbees(lhs_sym, count, owner->node_id);
}

void execution_statet::ex_state_level2t::rename(expr2tc &identifier)
{
  renaming::level2t::rename(identifier);
}

dfs_execution_statet::~dfs_execution_statet()
{
  // Delete target; or if we're encoding at runtime, pop a context.
  if (smt_during_symex)
    target->pop_ctx();
}

std::shared_ptr<execution_statet> dfs_execution_statet::clone() const
{
  std::shared_ptr<dfs_execution_statet> d =
    std::make_shared<dfs_execution_statet>(*this);

  // Duplicate target equation; or if we're encoding at runtime, push a context.
  if (smt_during_symex)
  {
    d->target = target;
    d->target->push_ctx();
  }
  else
  {
    d->target = target->clone();
  }

  return d;
}

schedule_execution_statet::~schedule_execution_statet()
{
  // Don't delete equation. Schedule requires all this data.
}

std::shared_ptr<execution_statet> schedule_execution_statet::clone() const
{
  std::shared_ptr<schedule_execution_statet> s =
    std::make_shared<schedule_execution_statet>(*this);

  // Don't duplicate target equation.
  s->target = target;
  return s;
}

void schedule_execution_statet::claim(
  const expr2tc &expr,
  const std::string &msg,
  bool user_assertion)
{
  unsigned int tmp_total, tmp_remaining, tmp_simplified;

  tmp_total = total_claims;
  tmp_remaining = remaining_claims;
  tmp_simplified = simplified_claims;
  execution_statet::claim(expr, msg, user_assertion);

  tmp_total = total_claims - tmp_total;
  tmp_remaining = remaining_claims - tmp_remaining;
  tmp_simplified = simplified_claims - tmp_simplified;

  *ptotal_claims += tmp_total;
  *premaining_claims += tmp_remaining;
  *psimplified_claims += tmp_simplified;
}

execution_statet::state_hashing_level2t::state_hashing_level2t(
  execution_statet &ref)
  : ex_state_level2t(ref)
{
}

std::shared_ptr<renaming::level2t>
execution_statet::state_hashing_level2t::clone() const
{
  return std::make_shared<state_hashing_level2t>(*this);
}

void execution_statet::state_hashing_level2t::make_assignment(
  expr2tc &lhs_sym,
  const expr2tc &const_value,
  const expr2tc &assigned_value)
{
  renaming::level2t::make_assignment(lhs_sym, const_value, assigned_value);

  // If there's no body to the assignment, don't hash.
  if (!is_nil_expr(assigned_value))
  {
    // XXX - consider whether to use l1 names instead. Recursion, reentrancy.
    std::size_t hash = owner->update_hash_for_assignment(assigned_value);
    std::string orig_name = to_symbol2t(lhs_sym).thename.as_string();
    current_hashes[orig_name] = hash;
  }
}

std::size_t
execution_statet::state_hashing_level2t::generate_l2_state_hash() const
{
  // Combine each (variable, value-hash) pair into one size_t fingerprint.
  // current_hashes is an ordered map, so iteration order is stable within a
  // run (the order tracks irep_idt intern indices, so the fingerprint is a
  // valid intra-run dedup key but is not reproducible across runs — same as
  // the former SHA-1-over-this-map, so no behavioural change).
  // Mixing the key as well as the value makes the fingerprint sensitive to
  // *which* variable holds a value (not just the multiset of value hashes),
  // which tightens interleaving dedup — fewer false collisions, less
  // over-pruning.
  std::size_t h = 0;
  for (const auto &current_hashe : current_hashes)
  {
    esbmct::hash_combine(h, current_hashe.first);
    esbmct::hash_combine(h, current_hashe.second);
  }
  return h;
}
