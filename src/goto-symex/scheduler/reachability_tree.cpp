#include <goto-programs/goto_functions.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <irep2/irep2_expr.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/base/prefix.h>
#include <util/message/message.h>
#include <util/irep/std_expr.h>

reachability_treet::reachability_treet(
  goto_functionst &goto_functions,
  const namespacet &ns,
  optionst &opts,
  std::shared_ptr<symex_targett> target,
  contextt &context)
  : goto_functions(goto_functions),
    permanent_context(context),
    ns(ns),
    options(opts)
{
  // Put a few useful symbols in the symbol table.
  symbolt sym;
  sym.set_type(get_bool_type());
  sym.id = execution_statet::guard_execution_name;
  sym.name = execution_statet::guard_execution_name;
  context.move(sym);

  CS_bound = atoi(options.get_option("context-bound").c_str());
  TS_slice = atoi(options.get_option("time-slice").c_str());
  state_hashing = options.get_bool_option("state-hashing");
  directed_interleavings = options.get_bool_option("direct-interleavings");
  interactive_ileaves = options.get_bool_option("interactive-ileaves");
  schedule = options.get_bool_option("schedule");
  smt_during_symex = options.get_bool_option("smt-during-symex");
  por = !options.get_bool_option("no-por");
  // --schedule and --direct-interleavings keep the pruning half of sleep sets
  // (dfs_explore_thread and erase_current_frame are shared) without the waking
  // half: generate_schedule_formula has no wake filter, and
  // --direct-interleavings drives the search by hand, so every frame looks
  // exhaustive. --data-races-check-only makes get_expr_globals record nothing,
  // so every footprint is empty and a sleeping thread could never wake.
  // --interactive-ileaves aborts when the search declines the user's thread,
  // which a sleep set is now a reason to do.
  sleep_sets = options.get_bool_option("sleep-sets") && !schedule &&
               !directed_interleavings && !interactive_ileaves &&
               !options.get_bool_option("data-races-check-only");
  cs_bound_pruned = false;
  target_template = std::move(target);

  readonly_global_opt =
    options.get_bool_option("cswitch-skip-readonly-globals");
  scan_program_writes();
  scan_address_taken();
  split_structs.analyse(
    goto_functions, ns, context, options, address_taken_locals);
}

/* Insert `name` into `out` if it names a storage-bearing user global. */
static void add_if_global(
  const irep_idt &name,
  const namespacet &ns,
  std::unordered_set<irep_idt, irep_id_hash> &out)
{
  const symbolt *s = ns.lookup(name);
  if (!s || is_esbmc_internal_symbol(name.as_string()))
    return;
  if (s->static_lifetime || s->get_type().is_dynamic_set())
    out.insert(name);
}

/* Walk expression e; any symbol2t that refers to a storage-bearing global is
 * inserted into `out`. A dereference seen as a (sub-)target flips
 * indirect_write: we cannot name the writee, so every address-taken global
 * must thereafter be treated as possibly written (see may_be_written). */
static void collect_write_targets(
  const expr2tc &e,
  const namespacet &ns,
  std::unordered_set<irep_idt, irep_id_hash> &out,
  bool &indirect_write)
{
  if (is_nil_expr(e))
    return;

  if (is_dereference2t(e))
  {
    indirect_write = true;
    return;
  }

  if (is_index2t(e))
    return collect_write_targets(
      to_index2t(e).source_value, ns, out, indirect_write);
  if (is_member2t(e))
    return collect_write_targets(
      to_member2t(e).source_value, ns, out, indirect_write);
  if (is_typecast2t(e))
    return collect_write_targets(
      to_typecast2t(e).from, ns, out, indirect_write);

  if (is_symbol2t(e))
    return add_if_global(to_symbol2t(e).thename, ns, out);

  e->foreach_operand([&](const expr2tc &sub) {
    collect_write_targets(sub, ns, out, indirect_write);
  });
}

/* Descend an lvalue to the named object it denotes, stopping at a dereference
 * (the address of `*p` exposes no statically-named object), and record it in
 * `globals` or, for a non-static local, in `locals`. */
static void collect_object_root(
  const expr2tc &e,
  const namespacet &ns,
  std::unordered_set<irep_idt, irep_id_hash> &globals,
  std::unordered_set<irep_idt, irep_id_hash> &locals)
{
  if (is_nil_expr(e) || is_dereference2t(e))
    return;
  if (is_index2t(e))
    return collect_object_root(to_index2t(e).source_value, ns, globals, locals);
  if (is_member2t(e))
    return collect_object_root(
      to_member2t(e).source_value, ns, globals, locals);
  if (is_typecast2t(e))
    return collect_object_root(to_typecast2t(e).from, ns, globals, locals);
  if (!is_symbol2t(e))
    return;
  const symbolt *s = ns.lookup(to_symbol2t(e).thename);
  if (s && !reachability_treet::has_shared_lifetime(*s))
    locals.insert(s->id);
  else
    add_if_global(to_symbol2t(e).thename, ns, globals);
}

/* Walk e; for every address_of(obj) sub-expression record the named object
 * whose address escapes. ESBMC lowers all array/function decay into an
 * explicit address_of, so this captures every way an object can enter a
 * pointer's value set. */
static void collect_address_taken(
  const expr2tc &e,
  const namespacet &ns,
  std::unordered_set<irep_idt, irep_id_hash> &globals,
  std::unordered_set<irep_idt, irep_id_hash> &locals)
{
  if (is_nil_expr(e))
    return;

  if (is_address_of2t(e))
    collect_object_root(to_address_of2t(e).ptr_obj, ns, globals, locals);
  // symex takes the operand's address when it runs __ESBMC_old.
  else if (
    is_sideeffect2t(e) &&
    to_sideeffect2t(e).kind == sideeffect2t::allockind::old_snapshot)
    collect_object_root(to_sideeffect2t(e).operand, ns, globals, locals);

  e->foreach_operand([&](const expr2tc &sub) {
    collect_address_taken(sub, ns, globals, locals);
  });
}

/* Name of the function a FUNCTION_CALL targets, or an empty id when the callee
 * is reached through a pointer (no statically-known name). */
static irep_idt called_function_name(const goto_programt::instructiont &ins)
{
  const code_function_call2t &c = to_code_function_call2t(ins.code);
  if (is_symbol2t(c.function))
    return to_symbol2t(c.function).thename;
  return irep_idt();
}

/* Set of functions that may, directly or transitively, spawn a thread (i.e.
 * reach a call to the __ESBMC_spawn_thread intrinsic, which pthread_create
 * lowers to). A call to any of these is the point past which more than one
 * thread may be live. */
static std::unordered_set<irep_idt, irep_id_hash>
compute_thread_spawners(const goto_functionst &goto_functions)
{
  const irep_idt spawn_intrinsic("c:@F@__ESBMC_spawn_thread");

  std::unordered_set<irep_idt, irep_id_hash> spawners;
  std::unordered_map<
    irep_idt,
    std::unordered_set<irep_idt, irep_id_hash>,
    irep_id_hash>
    callers;

  forall_goto_functions (f_it, goto_functions)
  {
    for (const auto &ins : f_it->second.body.instructions)
    {
      if (!ins.is_function_call())
        continue;
      const irep_idt callee = called_function_name(ins);
      if (callee.empty())
        continue;
      if (callee == spawn_intrinsic)
        spawners.insert(f_it->first);
      callers[callee].insert(f_it->first);
    }
  }

  // The intrinsic itself is the spawn point, so a direct call to it (a body
  // that bypasses the pthread_create wrapper) is recognised too.
  spawners.insert(spawn_intrinsic);

  // Propagate "may spawn" up the call graph to a fixpoint: any function that
  // calls a spawner is itself a spawner.
  std::vector<irep_idt> work(spawners.begin(), spawners.end());
  while (!work.empty())
  {
    const irep_idt f = work.back();
    work.pop_back();
    auto it = callers.find(f);
    if (it == callers.end())
      continue;
    for (const auto &caller : it->second)
      if (spawners.insert(caller).second)
        work.push_back(caller);
  }
  return spawners;
}

/* Instructions of `body` that may execute after a thread has been spawned:
 * every instruction reachable in the CFG (following gotos and loop back-edges)
 * from a call to a thread-spawning function, including the spawning call
 * itself. A write that lies outside this set runs while `body` is still the
 * only live thread, so it cannot race with any other thread. */
static std::unordered_set<const goto_programt::instructiont *>
instructions_after_spawn(
  const goto_programt &body,
  const std::unordered_set<irep_idt, irep_id_hash> &spawners)
{
  std::unordered_set<const goto_programt::instructiont *> reachable;
  std::vector<goto_programt::const_targett> work;

  for (auto it = body.instructions.begin(); it != body.instructions.end(); ++it)
    if (
      it->is_function_call() && spawners.count(called_function_name(*it)) != 0)
      work.push_back(it);

  while (!work.empty())
  {
    const goto_programt::const_targett cur = work.back();
    work.pop_back();
    if (cur == body.instructions.end() || !reachable.insert(&*cur).second)
      continue;
    goto_programt::const_targetst succs;
    body.get_successors(cur, succs);
    for (const auto &s : succs)
      work.push_back(s);
  }
  return reachable;
}

void reachability_treet::scan_program_writes()
{
  if (!readonly_global_opt)
    return;

  // Functions whose invocation may bring a second thread to life.
  const std::unordered_set<irep_idt, irep_id_hash> spawners =
    compute_thread_spawners(goto_functions);

  // The entry function runs as the main thread. Writes it performs strictly
  // before it spawns the first thread are single-threaded and cannot race, so
  // they must not mark their target as written (e.g. `global = 100;` issued in
  // main before pthread_create leaves `global` read-only for the other
  // threads).
  const irep_idt entry =
    "c:@F@" + (config.main.empty() ? std::string("main") : config.main);

  Forall_goto_functions (f_it, goto_functions)
  {
    if (f_it->first == "__ESBMC_main")
      continue;

    // For the entry function, restrict write collection to the instructions
    // that may run after the first spawn. Only engaged when the entry actually
    // spawns a thread itself; otherwise every write is collected, keeping the
    // analysis sound (a never-spawning entry means either no threads exist or
    // they are created down a path we conservatively treat as concurrent).
    std::unordered_set<const goto_programt::instructiont *> concurrent;
    bool filter_entry = false;
    if (f_it->first == entry)
    {
      concurrent = instructions_after_spawn(f_it->second.body, spawners);
      filter_entry = !concurrent.empty();
    }

    for (const auto &ins : f_it->second.body.instructions)
    {
      if (is_nil_expr(ins.code))
        continue;

      if (filter_entry && concurrent.count(&ins) == 0)
        continue;

      if (ins.is_assign())
      {
        const code_assign2t &a = to_code_assign2t(ins.code);
        collect_write_targets(
          a.target, ns, ever_written_globals, any_indirect_write);
      }
      else if (ins.is_function_call())
      {
        const code_function_call2t &c = to_code_function_call2t(ins.code);
        if (!is_nil_expr(c.ret))
          collect_write_targets(
            c.ret, ns, ever_written_globals, any_indirect_write);
        // Writes via pointer arguments are picked up when the callee body is
        // scanned (every function body participates in this loop).
      }
    }
  }
}

void reachability_treet::scan_address_taken()
{
  // Scan all functions, including __ESBMC_main, where file-scope initialisers
  // such as `int *gp = &g;` live.
  Forall_goto_functions (f_it, goto_functions)
    for (const auto &ins : f_it->second.body.instructions)
    {
      collect_address_taken(
        ins.code, ns, pointer_writable_globals, address_taken_locals);
      collect_address_taken(
        ins.guard, ns, pointer_writable_globals, address_taken_locals);
    }

  if (!readonly_global_opt)
    return;
  // Writing a const object is UB (C11 6.7.3p6), so no thread changes one. The
  // pointer check reports such a write as "write access to const object".
  for (auto it = pointer_writable_globals.begin();
       it != pointer_writable_globals.end();)
    it = dereferencet::is_const_static(*ns.lookup(*it))
           ? pointer_writable_globals.erase(it)
           : std::next(it);
}

void reachability_treet::setup_for_new_explore()
{
  std::shared_ptr<symex_targett> targ;

  /* Object names must depend on (program, options) alone, not on how many
   * objects earlier explorations in this process minted (R15) -- but only
   * across *independent* runs. --incremental-bmc builds a fresh bmct per k
   * iteration and hands each the same context, so renumbering there re-mints a
   * name the previous iteration already bound at a different type, and the two
   * meet in one formula as operands of different sort width.
   *
   * The context is fresh exactly when the run is independent, so let it
   * decide: an untouched context has minted no object yet. Keying on the
   * context *address* would be wrong -- a freed context can be reallocated at
   * the same address, skipping the reset precisely when it is needed. */
  /* Object names must depend on (program, options) alone, not on how many
   * objects earlier explorations in this process minted (R15) -- but only
   * across *independent* runs. --incremental-bmc builds a fresh bmct per k
   * iteration and hands each the same context, so renumbering there re-mints a
   * name the previous iteration already bound at a different type, and the two
   * meet in one formula as operands of different sort width.
   *
   * The context is fresh exactly when the run is independent, so let it
   * decide: a context that has minted no object yet holds no `symex_dynamic::`
   * symbol. Keying on the context *address* would be wrong -- a freed context
   * can be reallocated at the same address, skipping the reset precisely when
   * it is needed. */
  bool context_has_objects = false;
  permanent_context.foreach_operand([&context_has_objects](const symbolt &s) {
    if (has_prefix(s.id.as_string(), "symex_dynamic::"))
      context_has_objects = true;
  });

  if (!context_has_objects)
  {
    execution_statet::reset_dynamic_counter();
    dereferencet::reset_object_counter();
  }

  exploration_frames.clear();

  has_complete_formula = false;

  execution_statet *s;
  if (schedule)
  {
    schedule_target = target_template->clone();
    targ = schedule_target;
    s = reinterpret_cast<execution_statet *>(new schedule_execution_statet(
      goto_functions,
      ns,
      this,
      schedule_target,
      permanent_context,
      options,
      &schedule_total_claims,
      &schedule_remaining_claims,
      &schedule_simplified_claims,
      &schedule_bounded_loop_truncations));
  }
  else
  {
    targ = target_template->clone();
    s = reinterpret_cast<execution_statet *>(new dfs_execution_statet(
      goto_functions, ns, this, targ, permanent_context, options));
    schedule_target = nullptr;
  }

  exploration_framet frame;
  frame.state = std::shared_ptr<execution_statet>(s);
  frame.scheduler.reset(s->threads_state.size());
  exploration_frames.push_back(frame);
  cur_frame_it = exploration_frames.begin();
  targ->push_ctx(); // Start with a depth of 1.
}

execution_statet &reachability_treet::get_cur_state()
{
  assert(
    !exploration_frames.empty() && cur_frame_it != exploration_frames.end());
  return *cur_frame_it->state;
}

const execution_statet &reachability_treet::get_cur_state() const
{
  assert(
    !exploration_frames.empty() && cur_frame_it != exploration_frames.end());
  return *cur_frame_it->state;
}

bool reachability_treet::has_more_states()
{
  return !exploration_frames.empty();
}

void reachability_treet::scheduler_framet::ensure_thread_count(
  unsigned int count)
{
  if (explored_threads.size() < count)
    explored_threads.resize(count, false);
}

void reachability_treet::scheduler_framet::reset(unsigned int count)
{
  explored_threads.assign(count, false);
  sleeping.clear();
}

void reachability_treet::scheduler_framet::mark_all_explored(unsigned int count)
{
  ensure_thread_count(count);
  std::fill(explored_threads.begin(), explored_threads.end(), true);
}

bool reachability_treet::scheduler_framet::is_explored(unsigned int tid) const
{
  return tid < explored_threads.size() && explored_threads[tid];
}

void reachability_treet::scheduler_framet::mark_explored(unsigned int tid)
{
  ensure_thread_count(tid + 1);
  explored_threads[tid] = true;
}

bool reachability_treet::scheduler_framet::is_sleeping(unsigned int tid) const
{
  return sleeping.count(tid) != 0;
}

void reachability_treet::mark_search_truncated()
{
  assert(
    !exploration_frames.empty() && cur_frame_it != exploration_frames.end());
  cur_frame_it->exhaustive = false;
}

reachability_treet::scheduler_framet &
reachability_treet::get_cur_scheduler_frame()
{
  assert(
    !exploration_frames.empty() && cur_frame_it != exploration_frames.end());
  return cur_frame_it->scheduler;
}

const reachability_treet::scheduler_framet &
reachability_treet::get_cur_scheduler_frame() const
{
  assert(
    !exploration_frames.empty() && cur_frame_it != exploration_frames.end());
  return cur_frame_it->scheduler;
}

int reachability_treet::get_CS_bound() const
{
  return CS_bound;
}

bool reachability_treet::check_for_hash_collision() const
{
  const execution_statet &ex_state = get_cur_state();

  std::size_t hash = ex_state.generate_hash();
  auto it = hit_hashes.find(hash);
  if (it == hit_hashes.end())
    return false;

  // Without a context bound, CS_number never gates scheduling, so equal
  // fingerprints are bisimilar and any collision prunes soundly.
  if (CS_bound == -1)
    return true;

  // Under a context bound, prune only if the recorded state was reached at a
  // cswitch count no greater than the current one (i.e. with at least as much
  // remaining budget); otherwise the current state may reach interleavings the
  // recorded one cannot, and pruning would be unsound.
  return it->second <= ex_state.get_context_switch();
}

void reachability_treet::post_hash_collision_cleanup()
{
  get_cur_scheduler_frame().mark_all_explored(
    get_cur_state().threads_state.size());
}

void reachability_treet::update_hash_collision_set()
{
  execution_statet &ex_state = get_cur_state();

  std::size_t hash = ex_state.generate_hash();
  int cswitch = ex_state.get_context_switch();
  auto res = hit_hashes.emplace(hash, cswitch);
  // Keep the smallest cswitch per hash: most remaining budget subsumes the
  // rest.
  if (!res.second && cswitch < res.first->second)
    res.first->second = cswitch;
}

void reachability_treet::remove_hash_collision_entry()
{
  execution_statet &ex_state = get_cur_state();

  std::size_t hash = ex_state.generate_hash();
  hit_hashes.erase(hash);
}

void reachability_treet::create_next_state()
{
  execution_statet &ex_state = get_cur_state();

  if (next_thread_id != ex_state.threads_state.size())
  {
    get_cur_scheduler_frame().mark_explored(next_thread_id);

    auto new_state = ex_state.clone();
    exploration_frames.push_back(
      {new_state, scheduler_framet{}, next_thread_id});

    /* Make it active, make it follow on from previous state... */
    // Leaving a thread that has ended is not a preemption.
    const unsigned int from = new_state->get_active_state_number();
    if (from != next_thread_id && !new_state->threads_state[from].thread_ended)
      new_state->increment_context_switch();

    new_state->switch_to_thread(next_thread_id);
    new_state->update_after_switch_point();
    exploration_frames.back().scheduler.reset(new_state->threads_state.size());
    // cur_frame_it is still the parent, and a list push_back does not
    // invalidate it: the child starts from the parent's sleep set.
    if (sleep_sets)
      exploration_frames.back().scheduler.sleeping =
        get_cur_scheduler_frame().sleeping;
  }
}

bool reachability_treet::step_next_state()
{
  next_thread_id = decide_ileave_direction(get_cur_state());
  if (next_thread_id != get_cur_state().threads_state.size())
  {
    create_next_state();
    return true;
  }

  return false;
}

unsigned int
reachability_treet::decide_ileave_direction(execution_statet &ex_state)
{
  auto is_thread_schedulable = [&](int tid) {
    return check_thread_viable(tid, true) && dfs_explore_thread(tid);
  };

  signed int tid = 0, user_tid = 0;

  // Get thread ID from user if interactive mode is enabled
  get_cur_scheduler_frame().ensure_thread_count(ex_state.threads_state.size());
  tid = get_cur_state().active_thread + 1;
  if (interactive_ileaves)
  {
    tid = get_ileave_direction_from_user();
    user_tid = tid;
  }

  // Try finding a schedulable thread in the forward direction
  for (; tid < (int)ex_state.threads_state.size(); ++tid)
  {
    if (is_thread_schedulable(tid))
      break;
  }

  // If no thread was found, search in the reverse direction
  if (tid == (int)ex_state.threads_state.size())
  {
    for (tid = get_cur_state().active_thread; tid >= 0; --tid)
    {
      if (is_thread_schedulable(tid))
        break;
    }
  }

  // If no valid thread is found, set tid to the size of threads_state
  if (tid < 0)
    tid = ex_state.threads_state.size();

  // Validate user choice in interactive mode
  if (interactive_ileaves && tid != user_tid)
  {
    log_error("Ileave code selected different thread from user choice");
    abort();
  }

  return tid;
}

bool reachability_treet::is_has_complete_formula()
{
  return has_complete_formula;
}

void reachability_treet::switch_to_next_execution_state()
{
  auto it = cur_frame_it;
  ++it;

  if (it != exploration_frames.end())
  {
    cur_frame_it++;
  }
  else
  {
    if (step_next_state())
    {
      cur_frame_it++;
    }
    else
    {
      if (config.options.get_bool_option("print-stack-traces"))
        print_ileave_trace();
      has_complete_formula = true;
    }
  }
}

void reachability_treet::drain_to_unexplored(bool add_leak_checks)
{
  // Only the first frame drained ends a schedule; the rest are its ancestors.
  bool at_leaf = add_leak_checks;
  while (exploration_frames.size() > 0 && !step_next_state())
  {
    // Only fire the leak walker when every thread has reached a terminal
    // state — otherwise a still-running spawned thread may hold the only live
    // reference to a dynamic object via its stack frame, which the
    // globals-rooted reachability constraint misses and spuriously reports as
    // forgotten. See #4634.
    if (at_leaf && cur_frame_it->state->all_threads_terminal())
      cur_frame_it->state->add_memory_leak_checks();
    at_leaf = false;

    erase_current_frame();
  }

  if (exploration_frames.size() > 0)
    cur_frame_it++;
}

bool reachability_treet::reset_to_unexplored_state()
{
  // After executing up to a point where all threads have ended and returning
  // that equation to the caller, free and remove fully explored execution
  // states back to the point where there's an unexplored one.

  // Eliminate final execution state, then attempt to generate another one from
  // the last on the list. If we can, it's an unexplored state, if we can't,
  // all depths from the current execution state are explored, so delete it.

  erase_current_frame();
  drain_to_unexplored(/*add_leak_checks=*/false);

  if (exploration_frames.size() && !smt_during_symex)
  {
    // When backtracking, erase all the assertions from the equation before
    // continuing forwards. They've all already been checked, in the trace we
    // just backtracked from. Thus there's no point in checking them again.
    symex_target_equationt *eq =
      static_cast<symex_target_equationt *>(cur_frame_it->state->target.get());
    unsigned int num_asserts = eq->clear_assertions();

    // Remove them from the count of remaining assertions to check. This allows
    // for more traces to be discarded because they do not contain any
    // unchecked assertions.
    cur_frame_it->state->total_claims -= num_asserts;
    cur_frame_it->state->remaining_claims -= num_asserts;
  }

  return exploration_frames.size();
}

void reachability_treet::go_next_state()
{
  auto it = cur_frame_it;
  it++;
  if (it != exploration_frames.end())
    cur_frame_it++;
  else
    drain_to_unexplored(/*add_leak_checks=*/true);
}

void reachability_treet::print_ileave_trace() const
{
  int i = 0;

  log_status("Context switch trace for interleaving:");
  for (const auto &frame : exploration_frames)
  {
    log_status("Context switch point {}", i);
    frame.state->print_stack_traces(4);
    ++i;
  }
}

bool reachability_treet::check_thread_viable(unsigned int tid, bool quiet) const
{
  const execution_statet &ex = get_cur_state();

  if (get_cur_scheduler_frame().is_explored(tid))
  {
    if (!quiet)
      log_status("Thread unschedulable as it's already been explored");
    return false;
  }

  if (ex.threads_state.at(tid).call_stack.empty())
  {
    if (!quiet)
      log_status("Thread unschedulable due to empty call stack");
    return false;
  }

  if (ex.threads_state.at(tid).thread_ended)
  {
    if (!quiet)
      log_status("That thread has ended");
    return false;
  }

  if (ex.tid_is_set && ex.monitor_tid == tid)
  {
    if (!quiet)
      log_status("Can't context switch to a monitor thread");
    return false;
  }

  return true;
}

void reachability_treet::mark_active_thread_explored()
{
  get_cur_scheduler_frame().mark_explored(get_cur_state().active_thread);
}

// Whether tid is still an unexplored, awake, runnable switch target on this
// frame. Marking it explored is create_next_state's job, once the switch is
// actually taken -- deciding is not the same as going, and get_next_formula
// can bail between the two (#4482).
bool reachability_treet::dfs_explore_thread(unsigned int tid)
{
  if (get_cur_scheduler_frame().is_explored(tid))
    return false;

  if (get_cur_scheduler_frame().is_sleeping(tid))
  {
    ++reduction_stats.pruned_by_sleep;
    return false;
  }

  if (get_cur_state().threads_state.at(tid).call_stack.empty())
    return false;

  if (get_cur_state().threads_state.at(tid).thread_ended)
    return false;

  return true;
}

void reachability_treet::erase_current_frame()
{
  if (exploration_frames.empty())
    return;

  if (cur_frame_it == exploration_frames.begin())
  {
    cur_frame_it = exploration_frames.erase(cur_frame_it);
    return;
  }

  auto prev = std::prev(cur_frame_it);
  // An incomplete subtree makes the parent's incomplete too. Otherwise
  // everything reachable by taking this thread from the parent has now been
  // explored, so the parent's remaining successors need not take it again --
  // for as long as nothing dependent on the transition it took happens first.
  if (!cur_frame_it->exhaustive)
    prev->exhaustive = false;
  else if (sleep_sets && cur_frame_it->entered_via != UINT_MAX)
    prev->scheduler.sleeping[cur_frame_it->entered_via] =
      cur_frame_it->state->last_transition_footprint(cur_frame_it->entered_via);
  exploration_frames.erase(cur_frame_it);
  cur_frame_it = prev;
}

// A sleeping thread stays asleep only while the transitions taken since it was
// put to sleep remain independent of the one it would take. The transition just
// taken is only known once taken, so this runs after the step rather than at
// create_next_state.
void reachability_treet::wake_dependent_sleepers()
{
  if (!sleep_sets)
    return;

  scheduler_framet &f = get_cur_scheduler_frame();
  const execution_statet &es = get_cur_state();
  for (auto it = f.sleeping.begin(); it != f.sleeping.end();)
    it = es.check_mpor_dependency(es.active_thread, it->second)
           ? f.sleeping.erase(it)
           : std::next(it);
}

goto_symext::symex_resultt reachability_treet::get_next_formula()
{
  assert(!exploration_frames.empty() && "Must setup RT before exploring");

  while (!is_has_complete_formula())
  {
    while ((!get_cur_state().has_cswitch_point_occured() ||
            get_cur_state().check_if_ileaves_blocked()) &&
           get_cur_state().can_execution_continue())
      get_cur_state().symex_step(*this);

    if (state_hashing)
    {
      if (check_for_hash_collision())
      {
        ++reduction_stats.pruned_by_hash;
        post_hash_collision_cleanup();
        mark_search_truncated();
        break;
      }

      update_hash_collision_set();
    }

    wake_dependent_sleepers();

    if (por)
    {
      get_cur_state().calculate_mpor_constraints();
      if (get_cur_state().is_transition_blocked_by_mpor())
      {
        ++reduction_stats.pruned_by_mpor;
        // This transition is pruned by MPOR. If we already recorded its state
        // hash above, drop it again so the seen set reflects the state explored
        // before this transition rather than the pruned state.
        if (state_hashing)
          remove_hash_collision_entry();
        mark_search_truncated();
        break;
      }
    }
    next_thread_id = decide_ileave_direction(get_cur_state());

    // Deliberately not a truncation, and the whole reduction rests on it:
    // marking it makes sleep sets inert (01_malloc_19 goes 3 s -> >300 s).
    // interleaving_unviable is the *active* thread's guard, proven false by
    // is_cur_state_guard_false -- not a property of the whole state, so a
    // thread we decline to switch to here may still have a satisfiable guard.
    // What makes dropping the switch coverage-preserving is that every
    // assignment the active thread makes from here is guarded by false, so the
    // schedule this abandons is observationally equal to one that switches away
    // before the dead branch -- which is a sibling of this node, and explored.
    if (
      get_cur_state().interleaving_unviable &&
      next_thread_id != get_cur_state().active_thread)
      break;
    create_next_state();

    switch_to_next_execution_state();
  }

  // Only fire the leak walker on schedules whose tail is a genuine program
  // termination — every thread terminal. Otherwise a still-running spawned
  // thread may hold the only live reference to a dynamic object via its
  // stack frame; the leak walker's reachability constraint is rooted at
  // globals only, so it would spuriously report that object forgotten. The
  // DFS will produce the all-threads-terminal sibling schedule separately,
  // and the check fires correctly there. See #4634.
  if (cur_frame_it->state->all_threads_terminal())
    cur_frame_it->state->add_memory_leak_checks();

  has_complete_formula = false;
  ++reduction_stats.schedules_explored;

  get_cur_state().release_symex_caches();
  return get_cur_state().get_symex_result();
}

void reachability_treet::report_reduction_stats() const
{
  if (!reduction_stats.is_concurrent())
    return;

  log_status(
    "Schedule reduction: peak_threads {}, schedules_explored {}, "
    "pruned_by_mpor {}, pruned_by_hash {}, pruned_by_sleep {}, "
    "pruned_by_cs_bound {}",
    reduction_stats.peak_threads,
    reduction_stats.schedules_explored,
    reduction_stats.pruned_by_mpor,
    reduction_stats.pruned_by_hash,
    reduction_stats.pruned_by_sleep,
    reduction_stats.pruned_by_cs_bound);
}

bool reachability_treet::setup_next_formula()
{
  return reset_to_unexplored_state();
}

goto_symext::symex_resultt reachability_treet::generate_schedule_formula()
{
  while (has_more_states())
  {
    while ((!get_cur_state().has_cswitch_point_occured() ||
            get_cur_state().check_if_ileaves_blocked()) &&
           get_cur_state().can_execution_continue())
    {
      get_cur_state().symex_step(*this);
    }

    if (state_hashing)
    {
      if (check_for_hash_collision())
      {
        ++reduction_stats.pruned_by_hash;
        post_hash_collision_cleanup();
        mark_search_truncated();
        go_next_state();
        continue;
      }

      update_hash_collision_set();
    }

    next_thread_id = decide_ileave_direction(get_cur_state());

    create_next_state();

    go_next_state();
  }

  ++reduction_stats.schedules_explored;

  return goto_symext::symex_resultt(
    schedule_target,
    schedule_total_claims,
    schedule_remaining_claims,
    schedule_simplified_claims,
    schedule_bounded_loop_truncations);
}

goto_symext::symex_resultt reachability_treet::generate_partial_order_formula()
{
  // Above zero when an earlier run on this context, such as the previous k of
  // --incremental-bmc, minted heap objects.
  const unsigned first_dynamic = get_cur_state().get_dynamic_counter();
  // Targets only grow, so the passes end.
  for (;;)
  {
    partial_order_pointers.read.clear();
    partial_order_pointers.allocated.clear();
    partial_order_pointers.free_before_allocation.clear();
    partial_order_pointers.stale = false;
    execution_statet &ex_state = get_cur_state();
    // A thread spawned along the way is appended, so the bound is re-read.
    for (unsigned int tid = 0; tid < ex_state.threads_state.size(); ++tid)
    {
      ex_state.switch_to_thread(tid);
      if (tid == 0)
      {
        ex_state.record_heap_initial_writes();
        ex_state.clear_cancel_request(0);
      }
      while (ex_state.can_execution_continue())
        ex_state.symex_step(*this);
    }
    if (!partial_order_pointers.stale)
      break;
    if (smt_during_symex)
    {
      log_error(
        "--partial-order --smt-during-symex does not support a global pointer "
        "that a thread reads before another thread assigns it a new target");
      abort();
    }
    // Each pass must give a heap object the name its targets record.
    execution_statet::reset_dynamic_counter(first_dynamic);
    setup_for_new_explore();
  }

  // The leak check reads the valid bits after the last thread, and the
  // allocation set the bit that the free had cleared.
  if (!partial_order_pointers.free_before_allocation.empty())
  {
    log_error(
      "--partial-order does not support freeing a heap object before symex "
      "runs its allocation under --memory-leak-check yet, at {}",
      partial_order_pointers.free_before_allocation);
    abort();
  }
  execution_statet &ex_state = get_cur_state();
  ex_state.add_end_memory_leak_checks();
  ++reduction_stats.schedules_explored;
  ex_state.release_symex_caches();
  return ex_state.get_symex_result();
}
