#include <goto-programs/add_race_assertions.h>
#include <functional>
#include <goto-programs/exception_globals.h>
#include <goto-programs/remove_no_op.h>
#include <goto-programs/rw_set.h>
#include <pointer-analysis/value_sets.h>
#include <util/expr/expr_util.h>
#include <util/irep/migrate.h>
#include <irep2/irep2_guard.h>
#include <irep2/irep2_utils.h>
#include <util/base/prefix.h>
#include <util/irep/std_expr.h>
#include <util/symtab/symbol_generator.h>
#include <algorithm>
#include <map>
#include <set>

class w_guardst
{
public:
  explicit w_guardst(contextt &_context) : context(_context)
  {
  }

  expr2tc get_w_guard_expr(const rw_sett::entryt &entry)
  {
    return get_guard_symbol_expr(entry.original_expr);
  }

  // The value that records a write in its flag. Two conditional writes of one
  // statement can name the same object, so the one not taken keeps the flag.
  expr2tc get_w_guard_value(const rw_sett::entryt &entry)
  {
    if (entry.get_guard().is_true())
      return gen_true_expr();
    return or2tc(get_w_guard_expr(entry), entry.get_guard().as_expr());
  }

  // An access that is conditional races only when its guard holds. The guard is
  // read again here, so it counts only if its value is the statement's own. The
  // guard of a memory function's byte always counts: past the length, the
  // arbitrary byte index names memory that the function does not access.
  expr2tc get_assertion(const rw_sett::entryt &entry, const rw_sett &rw_set)
  {
    expr2tc no_race = not2tc(get_guard_symbol_expr(entry.original_expr));
    if (
      entry.guarded ||
      !rw_set.may_change_unreported(entry.get_guard().as_expr()))
      entry.get_guard().guard_expr(no_race);
    return no_race;
  }

  void add_initialization(goto_programt &goto_program);

protected:
  contextt &context;

  expr2tc get_guard_symbol_expr(const expr2tc &original_expr)
  {
    // Introduce a RACE_CHECK(&x) marker whose operand is the address of the
    // accessed object; goto_symext::replace_races_check lowers it to the
    // __ESBMC_races_flag slot for that (object, offset) during symbolic
    // execution.
    return races_check2tc(address_of2tc(original_expr->type, original_expr));
  }
};

void w_guardst::add_initialization(goto_programt &goto_program)
{
  // __ESBMC_races_flag is an infinite array of booleans indexed by a unique
  // (pointer object, byte offset) key (see goto_symext::replace_races_check).
  // Declare it and reset every slot to false at program entry.
  type2tc flag_type = array_type2tc(get_bool_type(), expr2tc(), true);
  expr2tc all_false = constant_array_of2tc(flag_type, gen_false_expr());

  symbolt new_symbol;
  new_symbol.id = "c:@F@__ESBMC_races_flag";
  new_symbol.name = new_symbol.id;
  set_symbol_type(new_symbol, flag_type);
  new_symbol.static_lifetime = true;
  new_symbol.set_value(all_false);
  const symbolt &flag = *context.move_symbol_to_context(new_symbol);

  expr2tc flag_symbol;
  migrate_expr(symbol_expr(flag), flag_symbol);

  goto_programt::targett t =
    goto_program.insert(goto_program.instructions.begin());
  t->type = ASSIGN;
  t->code = code_assign2tc(flag_symbol, all_false);

  symbolt byte_index;
  byte_index.id = byte_index.name = to_symbol2t(race_byte_index()).thename;
  set_symbol_type(byte_index, race_byte_index()->type);
  byte_index.lvalue = true;
  context.move_symbol_to_context(byte_index);
}

// The operational models' own bookkeeping (thread counters, join waiters, end
// values). The program cannot name these objects, so a flag set on one is only
// observed through a pointer the solver aims at it. pthread_trampoline writes
// them in an atomic region that ends the thread, so the deferred reset never
// runs and the flag would stay set for the rest of the run.
// A CUDA launch stores the kernel's arguments in the atomic region that starts
// its threads, so they would see the flag of a write that precedes them.
static bool is_model_internal(const expr2tc &access, const namespacet &ns)
{
  const expr2tc root = root_symbol(access);
  if (is_nil_expr(root))
    return false;
  const symbolt *s = ns.lookup(to_symbol2t(root).thename);
  return s &&
         (has_prefix(id2string(s->name), "__ESBMC_") ||
          s->location.get_file().as_string().ends_with("CUDA/call_kernel.h"));
}

static bool
flags_atomic_write(const rw_sett::entryt &entry, const namespacet &ns)
{
  return entry.w && !is_model_internal(entry.original_expr, ns);
}

// A stack local becomes shared between threads when its address reaches a newly
// spawned thread. Passing it straight to pthread_create is only the direct
// case: the address also reaches the thread when it is parked somewhere the
// thread can read it, either a global or another local that has itself escaped
// (`g = &i;`, or `p = &i;` with `&p` handed to pthread_create). Both leave the
// local race-eligible when accessed directly by name, and missing them drops
// the race entirely.
//
// The escape set stays deliberately narrow -- only locals whose address is
// stored into a global or an already-escaped object. Collecting *every*
// address-taken local floods large/CUDA kernels with race guards, and because
// each guard inserts yield() context-switch points it dilutes context-bounded
// search and can hide real races (issue #4424).
static void collect_thread_escaped_locals(
  const goto_programt &goto_program,
  const namespacet &ns,
  rw_sett::shared_localst &out)
{
  forall_goto_program_instructions (i_it, goto_program)
  {
    if (!i_it->is_function_call())
      continue;
    const code_function_call2t &call = to_code_function_call2t(i_it->code);
    if (!is_symbol2t(call.function))
      continue;
    if (!id2string(to_symbol2t(call.function).thename)
           .contains("pthread_create"))
      continue;
    for (const expr2tc &arg : call.operands)
      get_address_taken(arg, out);
  }

  /* Propagate through stores until nothing new escapes. Bounded by the number
   * of symbols, since `out` only ever grows. */
  bool changed = true;
  while (changed)
  {
    changed = false;
    forall_goto_program_instructions (i_it, goto_program)
    {
      if (!i_it->is_assign())
        continue;
      const code_assign2t &a = to_code_assign2t(i_it->code);

      const expr2tc dest = root_symbol(a.target);
      if (!is_nil_expr(dest))
      {
        const irep_idt &dname = to_symbol2t(dest).thename;
        const symbolt *dsym = ns.lookup(dname);
        if (!dsym)
          continue;
        // Another thread cannot read this thread's copy of a thread-local.
        if (
          (!dsym->static_lifetime || dsym->is_thread_local) &&
          !out.contains(dname))
          continue;
      }
      /* A nil root means the destination is a dereference (`*p = &i`), whose
       * target we cannot name here. Assume it may be reachable from a thread:
       * the alternative is to drop the store, which loses the race outright. */

      rw_sett::shared_localst taken;
      get_address_taken(a.source, taken);
      for (const irep_idt &n : taken)
        if (out.insert(n).second)
          changed = true;
    }
  }
}

// Parameter positions whose incoming pointer a function parks somewhere a
// thread may reach: stored into a global, through a dereference, or handed on
// to another function that does the same. `void set_ptr(int *q) { g = q; }`
// makes position 0 of set_ptr escaping, so `set_ptr(&i)` escapes `i`.
//
// Without this a local reaching a thread through a helper keeps its accesses
// unguarded and the race is lost. Keying on the position rather than on "any
// address-taken call argument" is what stops this from degenerating into the
// blanket escape set that floods large kernels (issue #4424).
using escaping_paramst = std::map<irep_idt, std::set<unsigned>>;

static escaping_paramst compute_escaping_params(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  escaping_paramst esc;

  bool changed = true;
  while (changed)
  {
    changed = false;
    forall_goto_functions (f_it, goto_functions)
    {
      if (!f_it->second.body_available)
        continue;
      if (!is_code_type(f_it->second.type))
        continue;
      const std::vector<irep_idt> &pnames =
        to_code_type(f_it->second.type).argument_names;

      for (unsigned i = 0; i < pnames.size(); i++)
      {
        if (pnames[i].empty() || esc[f_it->first].contains(i))
          continue;

        bool escapes = false;
        forall_goto_program_instructions (i_it, f_it->second.body)
        {
          if (i_it->is_assign())
          {
            const code_assign2t &a = to_code_assign2t(i_it->code);
            if (!mentions_symbol(a.source, pnames[i]))
              continue;
            /* A nil root is a store through a pointer: destination unknown. */
            const expr2tc dest = root_symbol(a.target);
            if (is_nil_expr(dest))
              escapes = true;
            else
            {
              const symbolt *d = ns.lookup(to_symbol2t(dest).thename);
              if (d && d->static_lifetime)
                escapes = true;
            }
          }
          else if (i_it->is_function_call())
          {
            const code_function_call2t &c = to_code_function_call2t(i_it->code);
            if (!is_symbol2t(c.function))
              continue;
            auto cit = esc.find(to_symbol2t(c.function).thename);
            if (cit == esc.end())
              continue;
            for (unsigned j = 0; j < c.operands.size(); j++)
              if (
                cit->second.contains(j) &&
                mentions_symbol(c.operands[j], pnames[i]))
                escapes = true;
          }
          if (escapes)
            break;
        }

        if (escapes)
        {
          esc[f_it->first].insert(i);
          changed = true;
        }
      }
    }
  }
  return esc;
}

// Escape every local whose address is passed at an escaping parameter position.
static void collect_escapes_through_calls(
  const goto_functionst &goto_functions,
  const escaping_paramst &esc,
  rw_sett::shared_localst &out)
{
  forall_goto_functions (f_it, goto_functions)
  {
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      if (!i_it->is_function_call())
        continue;
      const code_function_call2t &c = to_code_function_call2t(i_it->code);
      if (!is_symbol2t(c.function))
        continue;
      auto cit = esc.find(to_symbol2t(c.function).thename);
      if (cit == esc.end())
        continue;
      for (unsigned j = 0; j < c.operands.size(); j++)
        if (cit->second.contains(j))
          get_address_taken(c.operands[j], out);
    }
  }
}

// Collect the identifiers of every function whose *address* is taken in `e`
// (a function used as a value -- assigned to a function pointer, passed as an
// argument, stored in a struct field, etc.). Such a function may later be
// invoked through that pointer from a context this static analysis cannot see,
// so it must never be classified as "always executed atomically".
static void collect_address_taken_functions(
  const expr2tc &e,
  const goto_functionst &goto_functions,
  std::set<irep_idt> &escaped)
{
  if (is_nil_expr(e))
    return;

  if (is_symbol2t(e))
  {
    const irep_idt &name = to_symbol2t(e).thename;
    if (goto_functions.function_map.contains(name))
      escaped.insert(name);
  }

  e->foreach_operand([&goto_functions, &escaped](const expr2tc &op) {
    collect_address_taken_functions(op, goto_functions, escaped);
  });
}

// Compute the set of functions that are *always* executed inside an atomic
// region. A function qualifies when every direct call to it is made from an
// atomic context -- lexically inside an atomic_begin/end region, from the body
// of a __VERIFIER_atomic_* function (which goto_convert wraps in an atomic
// region), or from another always-atomic function -- and its address is never
// taken (so it cannot be reached via a function pointer from an unknown,
// possibly non-atomic, context).
//
// Accesses inside such a function can never participate in a data race: at
// every invocation the thread holds the global atomic lock, so no other thread
// runs concurrently. The data-race instrumenter must therefore treat their
// bodies as atomic, exactly as it already does for the lexically-wrapped body
// of a __VERIFIER_atomic_* function. Without this, a shared read in a helper
// reached only from a __VERIFIER_atomic_* function -- e.g. isEmpty() reading
// the shared `top` in SV-COMP's pthread-ext/25_stack, invoked only from
// __VERIFIER_atomic_assert -- is instrumented as a non-atomic access and
// reports a spurious race against a concurrent atomic writer (issues
// #5133-#5135).
//
// Sound by construction: a function is suppressed only when *every* path to it
// is atomic, so no genuinely racy (non-atomic) access is ever hidden. A
// function with a single non-atomic call site, no call site at all (e.g. a
// thread entry point), or an escaping address is left fully instrumented.
//
// Precision limitation (not a soundness issue): a recursive helper reached only
// from atomic contexts is not classified, because the fixpoint requires the
// caller to already be atomic and a function in a recursion cycle never reaches
// that state. Such helpers stay fully instrumented -- they are over-, never
// under-approximated -- so no race is hidden; the original false alarm simply
// persists for that (rare) shape.
/// Direct callees of @p body, plus every function whose address it takes (a
/// function pointer may be called from anywhere, so counting it as a callee
/// only ever over-approximates reachability).
static void collect_callees(const goto_programt &body, std::set<irep_idt> &out)
{
  auto add_address_taken = [&out](const expr2tc &e) {
    if (is_nil_expr(e))
      return;
    std::function<void(const expr2tc &)> rec = [&](const expr2tc &sub) {
      if (is_nil_expr(sub))
        return;
      if (is_address_of2t(sub))
      {
        const expr2tc &ptr = to_address_of2t(sub).ptr_obj;
        if (is_symbol2t(ptr))
          out.insert(to_symbol2t(ptr).thename);
      }
      sub->foreach_operand(rec);
    };
    rec(e);
  };

  forall_goto_program_instructions (i_it, body)
  {
    if (i_it->is_function_call())
    {
      const code_function_call2t &call = to_code_function_call2t(i_it->code);
      if (is_symbol2t(call.function))
        out.insert(to_symbol2t(call.function).thename);
    }
    add_address_taken(i_it->code);
    add_address_taken(i_it->guard);
  }
}

static std::set<irep_idt>
closure(const goto_functionst &goto_functions, const std::set<irep_idt> &seeds)
{
  std::set<irep_idt> seen;
  std::vector<irep_idt> work(seeds.begin(), seeds.end());
  while (!work.empty())
  {
    irep_idt f = work.back();
    work.pop_back();
    if (!seen.insert(f).second)
      continue;
    auto it = goto_functions.function_map.find(f);
    if (it == goto_functions.function_map.end() || !it->second.body_available)
      continue;
    std::set<irep_idt> callees;
    collect_callees(it->second.body, callees);
    for (const irep_idt &c : callees)
      if (!seen.contains(c))
        work.push_back(c);
  }
  return seen;
}

/// Functions that provably run before any thread exists.
///
/// __ESBMC_main performs the program's initialisation and then calls the entry
/// point; only code reachable from the entry point ever creates a thread. So
/// everything __ESBMC_main calls *before* its first spawn-reaching callee runs
/// single-threaded, and those accesses cannot race with anything.
///
/// Worth suppressing rather than merely correct to suppress: each instrumented
/// access costs a yield and two updates of the (infinite) race-flag array, and
/// the Python frontend's generated `python_init` alone carries ~78 of them
/// (github #6610). A function that also runs after the entry point is excluded,
/// so this never hides an access that could race.
static std::set<irep_idt>
compute_pre_thread_functions(const goto_functionst &goto_functions)
{
  auto entry = goto_functions.function_map.find(goto_functions.main_id());
  if (
    entry == goto_functions.function_map.end() || !entry->second.body_available)
    return {};

  // Callees of __ESBMC_main in program order, split at the first one from
  // which a thread spawn is reachable -- that is the entry point.
  std::vector<irep_idt> ordered;
  forall_goto_program_instructions (i_it, entry->second.body)
    if (i_it->is_function_call())
    {
      const code_function_call2t &call = to_code_function_call2t(i_it->code);
      if (is_symbol2t(call.function))
        ordered.push_back(to_symbol2t(call.function).thename);
    }

  std::set<irep_idt> before;
  std::set<irep_idt> after;
  bool seen_spawner = false;
  for (const irep_idt &callee : ordered)
  {
    const std::set<irep_idt> reach = closure(goto_functions, {callee});
    if (!seen_spawner && reach.contains("c:@F@__ESBMC_spawn_thread"))
      seen_spawner = true;
    (seen_spawner ? after : before).insert(callee);
  }

  if (!seen_spawner)
    return {}; // single-threaded program: nothing to gain

  std::set<irep_idt> pre = closure(goto_functions, before);
  const std::set<irep_idt> post = closure(goto_functions, after);
  for (const irep_idt &f : post)
    pre.erase(f);
  return pre;
}

static std::set<irep_idt>
compute_always_atomic_functions(const goto_functionst &goto_functions)
{
  std::set<irep_idt> escaped;

  // Per direct call site: the caller, and whether the call instruction is
  // lexically inside an atomic region of that caller.
  struct callsitet
  {
    irep_idt caller;
    bool lexically_atomic;
  };
  std::map<irep_idt, std::vector<callsitet>> callsites;

  forall_goto_functions (f_it, goto_functions)
  {
    const irep_idt &caller = f_it->first;
    // Lexical atomic nesting depth. goto_convert emits balanced
    // atomic_begin/end regions, so the count stays >= 0; an end is only honored
    // while inside a region. Any residual imbalance would merely under-count
    // (treat a call as non-atomic), which is the safe, race-preserving
    // direction.
    int atomic_depth = 0;
    forall_goto_program_instructions (i_it, f_it->second.body)
    {
      if (i_it->is_atomic_begin())
        ++atomic_depth;
      else if (i_it->is_atomic_end() && atomic_depth > 0)
        --atomic_depth;
      else if (i_it->is_function_call())
      {
        const code_function_call2t &call = to_code_function_call2t(i_it->code);
        collect_address_taken_functions(call.ret, goto_functions, escaped);
        for (const expr2tc &arg : call.operands)
          collect_address_taken_functions(arg, goto_functions, escaped);

        if (is_symbol2t(call.function))
          callsites[to_symbol2t(call.function).thename].push_back(
            {caller, atomic_depth > 0});
        else
          // indirect call through a pointer: its target set was already
          // captured as escaped at the pointer's definition site
          collect_address_taken_functions(
            call.function, goto_functions, escaped);
      }
      else
      {
        if (!is_nil_expr(i_it->code))
          collect_address_taken_functions(i_it->code, goto_functions, escaped);
        if (!is_nil_expr(i_it->guard))
          collect_address_taken_functions(i_it->guard, goto_functions, escaped);
      }
    }
  }

  // Seed with the lexically-wrapped __VERIFIER_atomic_* functions, then close
  // under "every call site is atomic" to a fixpoint. The prefix must match the
  // one goto_convert_functions.cpp uses to wrap these bodies in atomic regions.
  std::set<irep_idt> always_atomic;
  forall_goto_functions (f_it, goto_functions)
    if (has_prefix(id2string(f_it->first), "c:@F@__VERIFIER_atomic_"))
      always_atomic.insert(f_it->first);

  bool changed = true;
  while (changed)
  {
    changed = false;
    for (const auto &entry : callsites)
    {
      const irep_idt &callee = entry.first;
      if (always_atomic.contains(callee) || escaped.contains(callee))
        continue;

      bool all_atomic = true;
      for (const callsitet &cs : entry.second)
        if (!cs.lexically_atomic && !always_atomic.contains(cs.caller))
        {
          all_atomic = false;
          break;
        }

      if (all_atomic)
      {
        always_atomic.insert(callee);
        changed = true;
      }
    }
  }

  return always_atomic;
}

static bool has_write(const rw_sett &rw_set)
{
  return std::any_of(
    rw_set.entries.begin(), rw_set.entries.end(), [](const auto &entry) {
      return entry.second.w;
    });
}

// Declare the byte index before pos, with a nondeterministic value, if an
// access in rw_set uses it.
static void declare_byte_index(
  goto_programt &goto_program,
  goto_programt::targett pos,
  const goto_programt::instructiont &access,
  const rw_sett &rw_set)
{
  const expr2tc index = race_byte_index();
  const irep_idt &name = to_symbol2t(index).thename;
  if (
    std::none_of(
      rw_set.entries.begin(), rw_set.entries.end(), [&](const auto &entry) {
        return mentions_symbol(entry.second.original_expr, name);
      }))
    return;

  const auto add = [&](goto_program_instruction_typet type, expr2tc code) {
    goto_programt::targett t = goto_program.insert(pos);
    t->type = type;
    t->code = code;
    t->function = access.function;
    t->location = access.location;
  };
  add(DECL, code_decl2tc(index->type, name));
  add(
    ASSIGN,
    code_assign2tc(
      index,
      sideeffect2tc(
        index->type,
        expr2tc(),
        expr2tc(),
        std::vector<expr2tc>(),
        type2tc(),
        sideeffect2t::allockind::nondet)));
}

// For a call that runs a body, rw_sett records a write only for its `ret`.
static bool stores_call_result_in_shared(
  const goto_programt::instructiont &instruction,
  const rw_sett &rw_set,
  const namespacet &ns)
{
  return instruction.is_function_call() &&
         call_runs_body(instruction.code, ns) && has_write(rw_set);
}

// A call that runs a body is emitted after the atomic block, like a return or
// goto: inside it the callee would run under the atomic lock.
static bool emitted_after_atomic_block(
  const goto_programt::instructiont &instruction,
  const namespacet &ns)
{
  return instruction.is_return() || instruction.is_goto() ||
         (instruction.is_function_call() &&
          call_runs_body(instruction.code, ns));
}

// The `IF __ESBMC_exc_thrown GOTO dispatch` that remove_exceptions places
// behind a call.
static bool
is_exception_dispatch(const goto_programt::instructiont &instruction)
{
  return instruction.is_goto() && is_symbol2t(instruction.guard) &&
         to_symbol2t(instruction.guard).thename == exception_globals::thrown_id;
}

// Pass one value of the call at call_it through the local tmp:
// `DECL tmp; load; call; store; DEAD tmp`, where load or store may be nil.
// The DECL takes the call's place, so a jump to the call still declares tmp.
// The store goes after the exception-dispatch guards remove_exceptions puts
// behind the call: a callee that throws does not assign its result.
static void split_call(
  goto_programt &goto_program,
  goto_programt::targett call_it,
  const expr2tc &tmp,
  const expr2tc &load,
  const expr2tc &call,
  const expr2tc &store)
{
  goto_programt::instructiont original;
  original.swap(*call_it);
  const auto fill = [&original](
                      goto_programt::instructiont &instruction,
                      goto_program_instruction_typet type,
                      const expr2tc &code) {
    instruction.type = type;
    instruction.code = code;
    instruction.function = original.function;
    instruction.location = original.location;
  };
  const irep_idt &id = to_symbol2t(tmp).thename;
  goto_programt::targett next = std::next(call_it);

  fill(*call_it, DECL, code_decl2tc(tmp->type, id));
  if (!is_nil_expr(load))
    fill(*goto_program.insert(next), ASSIGN, load);
  original.code = call;
  *goto_program.insert(next) = original;
  while (next != goto_program.instructions.end() &&
         is_exception_dispatch(*next))
    ++next;
  if (!is_nil_expr(store))
    fill(*goto_program.insert(next), ASSIGN, store);
  fill(*goto_program.insert(next), DEAD, code_dead2tc(tmp->type, id));
}

static bool is_thread_join(const expr2tc &function)
{
  if (!is_symbol2t(function))
    return false;
  const std::string name = to_symbol2t(function).thename.as_string();
  return name.starts_with("c:@F@pthread_join") || name == "c:@F@thrd_join";
}

// Access the shared memory of a call that runs a body in statements of their
// own, which are instrumented in turn: wrapping the call in an atomic block
// would run the callee under the atomic lock and hide its races. rw_sett
// records no argument of such a call, since the callee sees just its own copy.
// Moves one value; the new call is visited again.
static bool split_shared_call(
  contextt &context,
  goto_programt &goto_program,
  goto_programt::targett call_it,
  const rw_sett &rw_set,
  const rw_sett::shared_localst &shared_locals,
  symbol_generator &tmp_sym)
{
  const namespacet ns(context);
  if (!call_it->is_function_call() || !call_runs_body(call_it->code, ns))
    return false;

  const code_function_call2t call = to_code_function_call2t(call_it->code);
  const auto local = [&](const type2tc &type, const char *name) {
    return symbol2tc(type, tmp_sym.new_symbol(context, type, name).id);
  };
  if (stores_call_result_in_shared(*call_it, rw_set, ns))
  {
    const expr2tc tmp = local(call.ret->type, "call_result$");
    split_call(
      goto_program,
      call_it,
      tmp,
      expr2tc(),
      code_function_call2tc(tmp, call.function, call.operands),
      code_assign2tc(call.ret, tmp));
    return true;
  }

  // Reading a global thread id at every join would add switch points while the
  // threads are still running, for a value that is rarely written again.
  if (is_thread_join(call.function))
    return false;

  std::vector<expr2tc> operands = call.operands;
  for (expr2tc &operand : operands)
  {
    rw_sett accesses(ns, call_it, &shared_locals);
    accesses.read_rec(operand);
    if (accesses.entries.empty())
      continue;
    const expr2tc tmp = local(operand->type, "call_argument$");
    const expr2tc load = code_assign2tc(tmp, operand);
    operand = tmp;
    split_call(
      goto_program,
      call_it,
      tmp,
      load,
      code_function_call2tc(call.ret, call.function, operands),
      expr2tc());
    return true;
  }
  return false;
}

// The pthread operational models take their locks inside atomic regions;
// flagging those writes would make every lock operation an interleaving point.
static bool is_sync_primitive(const irep_idt &function)
{
  const std::string name = id2string(function);
  return name.contains("@F@pthread_") || name.contains("@F@__ESBMC_");
}

// The loops symex runs when it cannot model a call to __ESBMC_memcpy and the
// like in one step. The call itself is checked for a race, and its write flag
// is still set while the loop runs.
static bool is_memory_function_fallback(const irep_idt &function)
{
  return function == "c:@F@__memcpy_impl" ||
         function == "c:@F@__memmove_impl" || function == "c:@F@__memset_impl";
}

static goto_programt::instructiont
yield_instruction(contextt &context, const locationt &location)
{
  goto_programt::instructiont yield(FUNCTION_CALL);
  code_function_callt call;
  call.function() = symbol_expr(*context.find_symbol("c:@F@__ESBMC_yield"));
  migrate_expr(call, yield.code);
  yield.location = location;
  return yield;
}

void add_race_assertions(
  contextt &context,
  goto_programt &goto_program,
  w_guardst &w_guards,
  const rw_sett::shared_localst &shared_locals,
  bool body_is_atomic,
  bool track_atomic_writes,
  symbol_generator &tmp_sym)
{
  namespacet ns(context);

  // A function whose every invocation is atomic (see
  // compute_always_atomic_functions) executes its whole body inside the global
  // atomic lock, so -- like the lexically-wrapped body of a __VERIFIER_atomic_*
  // function -- none of its accesses can race. Start the body in the atomic
  // state so its shared reads/writes are handled by the atomic path below and
  // no spurious race assertion is emitted.
  bool is_atomic = body_is_atomic;

  // In data-races-check-only mode every interleaving point is derived from a
  // yield() call, and add_race_assertions only emits those around *non-atomic*
  // shared accesses (the branch below is guarded by !is_atomic). A thread that
  // executes back-to-back atomic regions therefore has no interleaving point
  // between them, so a data race that can only be exposed by another thread
  // interleaving *between* two atomic regions of the same thread is never
  // explored -> false negative (VERIFICATION SUCCESSFUL on a racy program).
  // Track whether the current atomic region touched shared state and, if so,
  // emit a yield() at its boundary (the ATOMIC_END handling below) so those
  // interleavings are generated. See https://github.com/esbmc/esbmc/issues/4423
  const bool races_only =
    config.options.get_bool_option("data-races-check-only");
  bool atomic_region_touched_shared = false;

  // Write flags of the shared writes performed inside the atomic region
  // currently being processed. They are set just before each in-region write
  // but reset only *after* the region's boundary yield (see ATOMIC_END
  // handling below), so the flag stays observable for one interleaving point.
  // See https://github.com/esbmc/esbmc/issues/4975
  std::list<expr2tc> atomic_write_guards;

  Forall_goto_program_instructions (i_it, goto_program)
  {
    goto_programt::instructiont &instruction = *i_it;

    if (instruction.is_atomic_begin())
    {
      is_atomic = true;
      atomic_region_touched_shared = false;
      atomic_write_guards.clear();
    }

    // Accesses inside an atomic region are not individually instrumented, but
    // we still need to know whether the region touched shared state so a
    // context-switch point can be created at its boundary (see note above).
    if (
      track_atomic_writes && is_atomic && !atomic_region_touched_shared &&
      (instruction.is_assign() || instruction.is_other() ||
       instruction.is_return() || instruction.is_goto() ||
       instruction.is_assert() || instruction.is_function_call() ||
       instruction.is_assume()))
    {
      const expr2tc &probe_expr =
        (instruction.is_goto() || instruction.is_assert()) ? instruction.guard
                                                           : instruction.code;
      if (!is_nil_expr(probe_expr))
      {
        rw_sett probe(ns, i_it, probe_expr);
        if (!probe.entries.empty())
          atomic_region_touched_shared = true;
      }
    }

    // A shared write that occurs *inside* an atomic region (e.g. the body of a
    // __VERIFIER_atomic_* function) is otherwise emitted as a bare assignment:
    // its write flag is never set, so a concurrent *non-atomic* access to the
    // same object in another thread can never observe a writer and the race is
    // missed -> false negative (VERIFICATION SUCCESSFUL on a racy program).
    // See https://github.com/esbmc/esbmc/issues/4975
    //
    // Set the write flag right before the in-region write; the matching reset
    // is deferred until after the atomic-region boundary yield (emitted at
    // ATOMIC_END below), so the flag stays observable across that single
    // interleaving point, mirroring the non-atomic instrumentation. No
    // assertion is added inside the atomic region on purpose: two
    // mutually-exclusive atomic writers must never race with each other, and a
    // check here would turn that race-free pattern into a spurious violation.
    if (track_atomic_writes && is_atomic && instruction.is_assign())
    {
      rw_sett rw_set(ns, i_it, instruction.code, &shared_locals);

      if (has_write(rw_set))
      {
        atomic_region_touched_shared = true;

        goto_programt::instructiont original_instruction;
        original_instruction.swap(instruction);

        instruction.make_skip();
        i_it++;

        // set the write flag(s) immediately before the original write -- set
        forall_rw_set_entries(
          e_it, rw_set) if (flags_atomic_write(e_it->second, ns))
        {
          const expr2tc guard_expr = w_guards.get_w_guard_expr(e_it->second);

          goto_programt::targett t = goto_program.insert(i_it);
          t->type = ASSIGN;
          t->code = code_assign2tc(
            guard_expr, w_guards.get_w_guard_value(e_it->second));
          t->location = original_instruction.location;
          i_it = ++t;

          // remember it so the reset can be emitted after the boundary yield
          atomic_write_guards.push_back(guard_expr);
        }

        // re-insert the original write
        goto_programt::targett t = goto_program.insert(i_it);
        *t = original_instruction;
        i_it = t; // loop's ++ advances past the original write
      }
    }

    if (
      (instruction.is_assign() || instruction.is_other() ||
       instruction.is_return() || instruction.is_goto() ||
       instruction.is_assert() || instruction.is_function_call() ||
       instruction.is_assume()) &&
      !is_atomic)
    {
      const expr2tc &rw_expr =
        (instruction.is_goto() || instruction.is_assert()) ? instruction.guard
                                                           : instruction.code;

      rw_sett rw_set(ns, i_it, rw_expr, &shared_locals);

      if (
        split_shared_call(
          context, goto_program, i_it, rw_set, shared_locals, tmp_sym))
        continue;

      if (rw_set.entries.empty())
        continue;

      goto_programt::instructiont original_instruction;
      original_instruction.swap(instruction);

      instruction.make_skip();
      i_it++;

      declare_byte_index(goto_program, i_it, original_instruction, rw_set);

      {
        goto_programt::targett t = goto_program.insert(i_it);
        *t = yield_instruction(context, original_instruction.location);
        i_it = ++t;
      }

      // Avoid adding too much thread interleaving by using atomic block
      // yield();
      // atomic {Assert tmp_A == 0; tmp_A = 1; A = n;}
      // tmp_A = 0;
      // See https://github.com/esbmc/esbmc/pull/1544
      goto_programt::targett t = goto_program.insert(i_it);
      *t = ATOMIC_BEGIN;
      i_it = ++t;

      // now add assertion for what is read and written
      forall_rw_set_entries(e_it, rw_set) if (!e_it->second.atomic)
      {
        goto_programt::targett t = goto_program.insert(i_it);

        t->make_assertion(w_guards.get_assertion(e_it->second, rw_set));
        t->location = original_instruction.location;
        t->location.user_provided(false);
        t->location.comment(e_it->second.get_comment());
        i_it = ++t;
      }

      // now add assignments for what is written -- set
      forall_rw_set_entries(e_it, rw_set) if (e_it->second.w)
      {
        goto_programt::targett t = goto_program.insert(i_it);

        t->type = ASSIGN;
        t->code = code_assign2tc(
          w_guards.get_w_guard_expr(e_it->second),
          w_guards.get_w_guard_value(e_it->second));

        t->location = original_instruction.location;
        i_it = ++t;
      }

      // insert original statement here
      // We need to keep all instructions before the return,
      // so when we process the return we need add the
      // original instruction at the end
      const bool original_after_block =
        emitted_after_atomic_block(original_instruction, ns);
      if (!original_after_block)
      {
        goto_programt::targett t = goto_program.insert(i_it);

        *t = original_instruction;
        i_it = ++t;
      }

      {
        goto_programt::targett t = goto_program.insert(i_it);

        *t = ATOMIC_END;
        i_it = ++t;
      }

      if (races_only)
      {
        goto_programt::targett t = goto_program.insert(i_it);
        *t = yield_instruction(context, original_instruction.location);
        i_it = ++t;
      }

      // now add assignments for what is written -- reset
      // only write operations need to be reset:
      // tmp_A = 0;
      forall_rw_set_entries(e_it, rw_set) if (e_it->second.w)
      {
        goto_programt::targett t = goto_program.insert(i_it);

        t->type = ASSIGN;
        t->code = code_assign2tc(
          w_guards.get_w_guard_expr(e_it->second), gen_false_expr());

        t->location = original_instruction.location;
        i_it = ++t;
      }

      if (original_after_block)
      {
        goto_programt::targett t = goto_program.insert(i_it);
        *t = original_instruction;
        i_it = ++t;
      }

      i_it--; // the for loop already counts us up
    }

    if (instruction.is_atomic_end())
    {
      is_atomic = false;

      // Emit an interleaving point right after an atomic region that accessed
      // shared state, so other threads may interleave between consecutive
      // atomic regions. Restricted to regions that touched shared state to
      // avoid growing the interleaving space for purely thread-local atomics.
      // See https://github.com/esbmc/esbmc/issues/4423
      if (track_atomic_writes && atomic_region_touched_shared)
      {
        atomic_region_touched_shared = false;

        goto_programt::targett after = i_it;
        ++after;
        goto_programt::targett t = goto_program.insert(after);
        *t = yield_instruction(context, instruction.location);
        i_it = t; // loop's ++ advances past the inserted yield

        // Reset the write flags of shared writes performed inside this atomic
        // region, *after* the boundary yield: the flag therefore stayed
        // observable for exactly one interleaving point (issue #4975). The
        // resets are inserted before `after` so they land right after the
        // yield, in order.
        for (const expr2tc &guard_expr : atomic_write_guards)
        {
          goto_programt::targett r = goto_program.insert(after);
          r->type = ASSIGN;
          r->code = code_assign2tc(guard_expr, gen_false_expr());
          r->location = instruction.location;
          i_it = r;
        }
      }

      atomic_write_guards.clear();
    }
  }

  remove_no_op(goto_program);
}

void add_race_assertions(contextt &context, goto_programt &goto_program)
{
  w_guardst w_guards(context);

  namespacet ns(context);
  rw_sett::shared_localst shared_locals;
  collect_thread_escaped_locals(goto_program, ns, shared_locals);

  // No call-graph context is available for a single program, so no function
  // can be proven always-atomic; instrument every access normally.
  symbol_generator tmp_sym("race_check::");
  add_race_assertions(
    context,
    goto_program,
    w_guards,
    shared_locals,
    /*body_is_atomic=*/false,
    config.options.get_bool_option("data-races-check-only"),
    tmp_sym);

  w_guards.add_initialization(goto_program);
  goto_program.update();
}

void add_race_assertions(contextt &context, goto_functionst &goto_functions)
{
  const bool races_only =
    config.options.get_bool_option("data-races-check-only");
  w_guardst w_guards(context);
  namespacet ns(context);
  symbol_generator tmp_sym("race_check::");

  // An escape analysis must see the whole program: a local declared in one
  // function may have its address taken there and be dereferenced in another
  // thread's entry function. Collect address-taken locals across every body
  // before instrumenting any of them.
  rw_sett::shared_localst shared_locals;
  collect_escapes_through_calls(
    goto_functions, compute_escaping_params(goto_functions, ns), shared_locals);
  forall_goto_functions (f_it, goto_functions)
    collect_thread_escaped_locals(f_it->second.body, ns, shared_locals);

  // A function reached only from atomic contexts runs its whole body under the
  // global atomic lock, so its accesses can never race and must be instrumented
  // as atomic (issues #5133-#5135). This is an interprocedural property, so it
  // is computed once over the whole call graph before any body is instrumented.
  const std::set<irep_idt> always_atomic =
    compute_always_atomic_functions(goto_functions);
  // No other thread sees what these access. A write flag they set would stay
  // set, and the first write after them would look like a race.
  const std::set<irep_idt> pre_thread =
    compute_pre_thread_functions(goto_functions);

  Forall_goto_functions (f_it, goto_functions)
    if (
      f_it->first != goto_functions.main_id() &&
      !pre_thread.contains(f_it->first) &&
      !is_memory_function_fallback(f_it->first))
      add_race_assertions(
        context,
        f_it->second.body,
        w_guards,
        shared_locals,
        always_atomic.contains(f_it->first),
        races_only || !is_sync_primitive(f_it->first),
        tmp_sym);

  // get "main"
  goto_functionst::function_mapt::iterator m_it =
    goto_functions.function_map.find(goto_functions.main_id());

  if (m_it != goto_functions.function_map.end())
  {
    goto_programt &main = m_it->second.body;
    w_guards.add_initialization(main);
  }

  goto_functions.update();
}
