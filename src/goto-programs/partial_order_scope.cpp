#include <goto-programs/partial_order_scope.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <util/base/filesystem.h>
#include <util/message/message.h>

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <string>

namespace
{
const std::string fn_prefix = "c:@F@";

std::string callee_name(const code_function_call2t &call)
{
  if (!is_symbol2t(call.function))
    return "";
  const std::string name = to_symbol2t(call.function).thename.as_string();
  return name.starts_with(fn_prefix) ? name.substr(fn_prefix.size()) : name;
}

bool is_supported_thread_call(const std::string &name)
{
  static const std::set<std::string> supported{
    "pthread_create",
    "pthread_join",
    "pthread_detach",
    "pthread_mutex_init",
    "pthread_mutex_lock",
    "pthread_mutex_unlock",
    "pthread_mutex_trylock",
    "pthread_spin_init",
    "pthread_spin_destroy",
    "pthread_spin_lock",
    "pthread_spin_lock_check",
    "pthread_spin_unlock",
    "pthread_spin_trylock",
    "pthread_rwlock_init",
    "pthread_rwlock_destroy",
    "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock",
    "pthread_rwlock_tryrdlock",
    "pthread_rwlock_trywrlock",
    "pthread_rwlock_unlock",
    // What the C frontend renames them to by default ...
    "pthread_join_noswitch",
    "pthread_mutex_lock_noassert",
    "pthread_mutex_unlock_noassert",
    // ... with --lock-order-check.
    "pthread_mutex_lock_nocheck",
    "pthread_mutex_unlock_nocheck",
    // ... and with --deadlock-check.
    "pthread_join_switch",
    "pthread_mutex_lock_check",
    "pthread_mutex_unlock_check",
    "pthread_rwlock_rdlock_check",
    "pthread_rwlock_wrlock_check",
    "pthread_mutex_destroy",
    "pthread_mutex_destroy_check",
    // Signals change nothing a wait observes, since a wait may wake at will.
    "pthread_cond_init",
    "pthread_cond_destroy",
    "pthread_cond_signal",
    "pthread_cond_broadcast",
    "pthread_cond_wait_nocheck",
    "pthread_cond_timedwait",
    "pthread_exit",
    "pthread_once",
    "pthread_cleanup_push",
    "pthread_cleanup_pop",
    "pthread_self",
    "pthread_equal",
    "pthread_key_create",
    "pthread_getspecific",
    "pthread_setspecific",
    "pthread_mutexattr_init",
    "pthread_mutexattr_destroy",
    "pthread_mutexattr_gettype",
    "pthread_mutexattr_settype",
    "pthread_mutexattr_getpshared",
    "pthread_mutexattr_setpshared",
    "pthread_mutexattr_getprotocol",
    "pthread_mutexattr_setprotocol",
    "pthread_mutexattr_getprioceiling",
    "pthread_mutexattr_setprioceiling",
    "pthread_cancel",
    "pthread_setcancelstate",
    "pthread_setcanceltype",
    "pthread_testcancel",
    "sem_init",
    "sem_destroy",
    "sem_getvalue",
    "sem_post",
    "sem_trywait",
    "sem_timedwait",
    "sem_wait_nocheck",
    "pthread_barrier_init",
    "pthread_barrier_destroy",
    "pthread_barrier_wait",
    "pthread_barrier_wait_check",
    "__ESBMC_atomic_begin",
    "__ESBMC_atomic_end",
    "__ESBMC_really_atomic_begin",
    "__ESBMC_really_atomic_end",
    "__ESBMC_terminate_thread",
    "__VERIFIER_atomic_begin",
    "__VERIFIER_atomic_end",
    // Inserted ahead of every atomic section; each thread runs to completion,
    // so it does nothing.
    "__ESBMC_yield"};
  // The operational model ignores thread, barrier, condition variable and
  // rwlock attributes, and a mutex's sharing and priority, so these calls only
  // set or read the caller's attribute object.
  return supported.count(name) != 0 || name.starts_with("pthread_attr_") ||
         name.starts_with("pthread_barrierattr_") ||
         name.starts_with("pthread_condattr_") ||
         name.starts_with("pthread_rwlockattr_");
}

/// The pthread call a C11 <threads.h> call's operational model makes, which
/// symex turns into events; empty if \p name is not one.
std::string pthread_counterpart(const std::string &name)
{
  static const std::map<std::string, std::string> counterparts{
    {"thrd_create", "pthread_create"},
    {"thrd_join", "pthread_join"},
    {"thrd_detach", "pthread_detach"},
    {"thrd_exit", "pthread_exit"},
    {"thrd_current", "pthread_self"},
    {"thrd_equal", "pthread_equal"},
    {"thrd_yield", "__ESBMC_yield"},
    {"thrd_sleep", "__ESBMC_yield"},
    {"mtx_init", "pthread_mutex_init"},
    {"mtx_lock", "pthread_mutex_lock"},
    {"mtx_timedlock", "pthread_mutex_lock"},
    {"mtx_unlock", "pthread_mutex_unlock"},
    {"mtx_trylock", "pthread_mutex_trylock"},
    {"mtx_destroy", "pthread_mutex_destroy"},
    {"cnd_init", "pthread_cond_init"},
    {"cnd_signal", "pthread_cond_signal"},
    {"cnd_broadcast", "pthread_cond_broadcast"},
    {"cnd_wait", "pthread_cond_wait_nocheck"},
    {"cnd_timedwait", "pthread_cond_wait_nocheck"},
    {"cnd_destroy", "pthread_cond_destroy"},
    {"call_once", "pthread_once"},
    {"tss_create", "pthread_key_create"},
    {"tss_get", "pthread_getspecific"},
    {"tss_set", "pthread_setspecific"}};
  auto it = counterparts.find(name);
  return it == counterparts.end() ? "" : it->second;
}

/// The callee's name, or that of the pthread call a C11 callee makes.
std::string pthread_name(const code_function_call2t &call)
{
  const std::string name = callee_name(call);
  const std::string pthread = pthread_counterpart(name);
  return pthread.empty() ? name : pthread;
}

/// Calls whose meaning depends on the scheduler or on a thread API the
/// prototype does not model yet.
bool is_unsupported_call(const std::string &name)
{
  if (is_supported_thread_call(name))
    return false;
  for (const char *prefix : {"pthread_", "sem_", "thrd_", "mtx_", "cnd_"})
    if (name.starts_with(prefix))
      return true;
  static const std::set<std::string> scheduler_intrinsics{
    "__ESBMC_switch_to",
    "__ESBMC_switch_away_from",
    "__ESBMC_spawn_thread",
    "__ESBMC_switch_to_monitor",
    "__ESBMC_switch_from_monitor",
    "__ESBMC_register_monitor",
    "__ESBMC_kill_monitor"};
  return scheduler_intrinsics.count(name) != 0;
}

/// The operational model's thread counters, which symex renames sequentially
/// rather than as events, so a user read would see one thread's view only.
std::string scheduler_state_name(const symbol2t &sym)
{
  static const std::set<std::string> counters{
    "__ESBMC_num_total_threads",
    "__ESBMC_num_threads_running",
    "__ESBMC_blocked_threads_count"};
  const std::string name = sym.thename.as_string();
  const std::string bare = name.starts_with("c:@") ? name.substr(3) : name;
  return counters.count(bare) != 0 ? bare : "";
}

bool is_null(const expr2tc &e)
{
  const expr2tc v = strip_typecasts(e);
  return is_constant(v) && !is_constant_string2t(v);
}

expr2tc root_of_part(expr2tc e)
{
  while (is_index2t(e) || is_member2t(e))
    e =
      is_index2t(e) ? to_index2t(e).source_value : to_member2t(e).source_value;
  return e;
}

bool is_global_address(const namespacet &ns, const expr2tc &e)
{
  if (!is_address_of2t(e))
    return false;
  const expr2tc obj = root_of_part(to_address_of2t(e).ptr_obj);
  return is_symbol2t(obj) &&
         is_partial_order_global(ns, to_symbol2t(obj).thename);
}

/// A shared global pointer, or a pointer element or field of a shared global.
bool is_shared_pointer(const namespacet &ns, const expr2tc &e)
{
  const expr2tc root = root_of_part(e);
  return is_symbol2t(root) && is_pointer_type(e->type) &&
         is_partial_order_global(ns, to_symbol2t(root).thename);
}

/// The values \p value gives \p part when assigned to the whole of the
/// object \p part is a part of: an array element takes every element's.
std::vector<expr2tc> part_values(const expr2tc &value, const expr2tc &part)
{
  if (is_symbol2t(part))
    return {value};
  std::vector<expr2tc> values;
  if (is_index2t(part))
  {
    const index2t &i = to_index2t(part);
    for (const expr2tc &whole : part_values(value, i.source_value))
      if (is_constant_array2t(whole))
        values.insert(
          values.end(),
          to_constant_array2t(whole).datatype_members.begin(),
          to_constant_array2t(whole).datatype_members.end());
      else if (is_constant_array_of2t(whole))
        values.push_back(to_constant_array_of2t(whole).initializer);
      else
        values.push_back(index2tc(part->type, whole, i.index));
    return values;
  }
  const member2t &m = to_member2t(part);
  for (const expr2tc &whole : part_values(value, m.source_value))
  {
    const std::optional<unsigned int> n =
      is_constant_struct2t(whole)
        ? struct_union_get_component_number(whole->type, m.member)
        : std::nullopt;
    values.push_back(
      n ? to_constant_struct2t(whole).datatype_members.at(*n)
        : member2tc(part->type, whole, m.member));
  }
  return values;
}

/// Calls \p f on each assignment to a shared global pointer, initialisers
/// included, with the instruction's location. A call that returns into the
/// pointer is an assignment too, and its value is the call itself (#11229).
/// A join that stores its result in the pointer assigns it an unknown value,
/// since the joined thread runs after the join in symex (#11236).
template <typename F>
void each_pointer_assignment(
  const goto_functionst &goto_functions,
  const namespacet &ns,
  F f)
{
  for (const auto &[name, fn] : goto_functions.function_map)
    for (const auto &instruction : fn.body.instructions)
    {
      expr2tc target, value;
      if (instruction.is_assign())
      {
        const code_assign2t &assign = to_code_assign2t(instruction.code);
        target = assign.target;
        value = assign.source;
      }
      else if (instruction.is_function_call())
      {
        const code_function_call2t &call =
          to_code_function_call2t(instruction.code);
        target = call.ret;
        value = instruction.code;
        const expr2tc result = callee_name(call).starts_with("pthread_join")
                                 ? strip_typecasts(call.operands.at(1))
                                 : expr2tc();
        if (!is_nil_expr(result) && is_address_of2t(result))
        {
          target = to_address_of2t(result).ptr_obj;
          value = unknown2tc(target->type);
        }
      }
      if (is_nil_expr(target))
        continue;
      target = strip_typecasts(target);
      if (is_shared_pointer(ns, target))
        f(partial_order_pointer_name(target), value, instruction.location);
      else if (
        is_symbol2t(target) &&
        is_partial_order_global(ns, to_symbol2t(target).thename))
        for (const expr2tc &part : partial_order_pointers_in(target))
          for (const expr2tc &v : part_values(value, part))
            f(partial_order_pointer_name(part), v, instruction.location);
    }
}

/// A local, parameter or `__thread` global whose address \p arg, a thread
/// argument, is, or nil. Symex names each by its level-1 instance, which
/// holds the thread that owns it.
expr2tc shared_local_of(const namespacet &ns, const expr2tc &arg)
{
  const expr2tc a = strip_typecasts(arg);
  if (!is_address_of2t(a))
    return expr2tc();
  const expr2tc obj = root_of_part(to_address_of2t(a).ptr_obj);
  if (!is_symbol2t(obj) || !is_partial_order_global_type(obj->type))
    return expr2tc();
  const symbolt *symbol = ns.lookup(to_symbol2t(obj).thename);
  return symbol && (!symbol->static_lifetime || symbol->is_thread_local)
           ? obj
           : expr2tc();
}

/// Calls \p f on each pthread_create in \p goto_functions.
template <typename F>
void each_thread_create(const goto_functionst &goto_functions, F f)
{
  for (const auto &[name, fn] : goto_functions.function_map)
    for (const auto &instruction : fn.body.instructions)
      if (
        instruction.is_function_call() &&
        callee_name(to_code_function_call2t(instruction.code)) ==
          "pthread_create")
        f(to_code_function_call2t(instruction.code));
}

/// The locals and parameters whose address may reach a thread argument or a
/// shared global pointer. A function may copy the address through other
/// locals or receive it through a parameter before passing it on.
class thread_arg_flowt
{
public:
  thread_arg_flowt(const goto_functionst &goto_functions, const namespacet &ns)
    : goto_functions(goto_functions), ns(ns)
  {
  }

  std::set<irep_idt> locals()
  {
    each_thread_create(
      goto_functions, [this](const code_function_call2t &call) {
        reach(call.operands.back());
      });
    each_pointer_assignment(
      goto_functions,
      ns,
      [this](const irep_idt &, const expr2tc &value, const locationt &) {
        if (!is_nil_expr(value) && !is_code_function_call2t(value))
          reach(value);
      });
    // A store through a pointer may land in a shared global, so a pass runs
    // even when no thread argument or global pointer named a local.
    do
    {
      changed = false;
      for (const auto &[name, fn] : goto_functions.function_map)
        if (is_partial_order_user_function(name, fn))
          for (const auto &instruction : fn.body.instructions)
            follow(instruction);
    } while (changed);
    return shared;
  }

private:
  const goto_functionst &goto_functions;
  const namespacet &ns;
  std::set<irep_idt> shared;
  /// Local pointers and parameters whose value may become a thread argument.
  std::set<irep_idt> carriers;
  bool changed = false;

  void reach(const expr2tc &e)
  {
    if (is_nil_expr(e))
      return;
    const expr2tc local = shared_local_of(ns, e);
    if (!is_nil_expr(local))
    {
      changed |= shared.insert(to_symbol2t(local).thename).second;
      return;
    }
    if (is_address_of2t(e))
    {
      const expr2tc obj = root_of_part(to_address_of2t(e).ptr_obj);
      if (is_dereference2t(obj))
        reach(to_dereference2t(obj).value);
      return;
    }
    if (is_symbol2t(e) && is_pointer_type(e->type))
    {
      const symbolt *symbol = ns.lookup(to_symbol2t(e).thename);
      if (symbol && !symbol->static_lifetime)
        changed |= carriers.insert(to_symbol2t(e).thename).second;
      return;
    }
    e->foreach_operand([this](const expr2tc &op) { reach(op); });
  }

  void follow(const goto_programt::instructiont &instruction)
  {
    if (instruction.is_assign())
    {
      const code_assign2t &assign = to_code_assign2t(instruction.code);
      const expr2tc target = strip_typecasts(assign.target);
      const expr2tc root = root_of_part(target);
      // A pointer stored in a shared local is read by the threads it is
      // shared with, so the address it holds is shared too. So is one stored
      // through a pointer, which may point into a shared global.
      if (
        (is_symbol2t(root) && (carriers.count(to_symbol2t(root).thename) ||
                               shared.count(to_symbol2t(root).thename))) ||
        (is_dereference2t(root) && is_pointer_type(target->type)))
        reach(assign.source);
      return;
    }
    if (!instruction.is_function_call())
      return;
    const code_function_call2t &call =
      to_code_function_call2t(instruction.code);
    if (!is_symbol2t(call.function))
      return;
    const auto callee =
      goto_functions.function_map.find(to_symbol2t(call.function).thename);
    if (
      callee == goto_functions.function_map.end() ||
      !is_code_type(callee->second.type))
      return;
    const auto &params = to_code_type(callee->second.type).argument_names;
    for (size_t i = 0; i < params.size() && i < call.operands.size(); i++)
      if (carriers.count(params[i]))
        reach(call.operands[i]);
  }
};

class scope_checkt
{
public:
  scope_checkt(const namespacet &ns, bool deadlocks)
    : ns(ns), deadlocks(deadlocks)
  {
  }

  bool check(const goto_functionst &goto_functions)
  {
    functions = &goto_functions;
    shared_locals = partial_order_shared_locals(goto_functions, ns);
    if (!check_initialisers(goto_functions))
      return false;
    scan_calls(goto_functions);
    for (const auto &[name, fn] : goto_functions.function_map)
    {
      if (!is_partial_order_user_function(name, fn))
        continue;
      in_main = name == "c:@F@main";
      if (!check_cleanup_calls(fn))
        return false;
      for (const auto &instruction : fn.body.instructions)
      {
        where = &instruction.location;
        if (!check_instruction(instruction))
          return false;
      }
    }
    return true;
  }

private:
  const namespacet &ns;
  const bool deadlocks;
  const locationt *where = nullptr;
  const goto_functionst *functions = nullptr;
  std::set<irep_idt> shared_locals;
  bool in_main = false;
  bool calls_exit = false;
  std::set<std::string> main_only{"pthread_key_create"};

  bool reject(const std::string &what, const locationt *at = nullptr) const
  {
    log_error(
      "--partial-order does not support {} yet, at {}",
      what,
      (at ? at : where)->as_string());
    return false;
  }

  bool check_instruction(const goto_programt::instructiont &instruction) const
  {
    if (instruction.is_function_call())
    {
      const code_function_call2t &call =
        to_code_function_call2t(instruction.code);
      // A direct callee is not an address taken.
      return (is_symbol2t(call.function) || check_expr(call.function)) &&
             check_c11_call(call) && check_call(call);
    }
    return check_expr(instruction.code) && check_expr(instruction.guard);
  }

  bool check_call(const code_function_call2t &call) const
  {
    const std::string name = sync_name(call);
    if (is_unsupported_call(name))
      return reject("a call to " + name);
    if (!check_deadlock_call(name))
      return false;

    if (!check_expr(call.ret) || !check_thread_args(name, call))
      return false;

    for (const expr2tc &arg : call.operands)
    {
      // The thread id and the mutex of a pthread call, and the semaphore of a
      // sem call, are passed by address. The model accesses a sem_t only in
      // atomic sections, so --data-races-check claims no race on it.
      if (
        (name.starts_with("pthread_") || name.starts_with("sem_")) &&
        is_address_of2t(arg) && is_symbol2t(to_address_of2t(arg).ptr_obj))
        continue;
      // A symex intrinsic writes through the pointer without recording events.
      // symex_input stores through symex_assign, which records them.
      static const std::set<std::string> input_calls{
        "scanf", "sscanf", "fscanf"};
      if (is_shared_address(arg) && !has_body(call) && !input_calls.count(name))
        return reject("passing the address of a global to " + name);
      if (!check_expr(arg))
        return false;
    }
    return true;
  }

  bool check_c11_call(const code_function_call2t &call) const
  {
    const std::string name = callee_name(call);
    if (pthread_counterpart(name).empty())
      return true;
    // mtx_timedlock's model may take a lock that waits forever where the call
    // would time out, and a condition wait wakes at will here.
    if (
      deadlocks && (name == "mtx_timedlock" || name == "cnd_wait" ||
                    name == "cnd_timedwait"))
      return reject("checking deadlocks with a call to " + name);
    return true;
  }

  bool check_deadlock_call(const std::string &name) const
  {
    // pthread_once, sem_wait and pthread_barrier_wait wait by an assumption,
    // which --deadlock-check reads as a bound cut. The deadlock claim takes
    // main's end for the process's end unless main calls pthread_exit, which
    // records its end. A condition wait wakes at will here, so it never
    // deadlocks.
    if (
      deadlocks &&
      (name == "__ESBMC_terminate_thread" || name == "pthread_once" ||
       name == "pthread_cond_timedwait" || name.starts_with("sem_") ||
       name == "pthread_barrier_wait_check"))
      return reject("checking deadlocks with a call to " + name);
    return true;
  }

  /// An indirect call reaches only user functions, as check_expr ensures,
  /// and skips a target without a body.
  bool has_body(const code_function_call2t &call) const
  {
    if (!is_symbol2t(call.function))
      return true;
    auto it = functions->function_map.find(to_symbol2t(call.function).thename);
    return it != functions->function_map.end() && it->second.body_available;
  }

  /// The thread API \p call names, or "" for a user function that only shares
  /// a prefix with one, as sem_wait_permit does. Symex matches pthread_ names
  /// by prefix, so a user function named so is still a sync call.
  std::string sync_name(const code_function_call2t &call) const
  {
    const std::string name = pthread_name(call);
    if (name.starts_with("pthread_") || !is_symbol2t(call.function))
      return name;
    auto it = functions->function_map.find(to_symbol2t(call.function).thename);
    return it != functions->function_map.end() &&
               is_partial_order_user_function(it->first, it->second)
             ? ""
             : name;
  }

  bool check_thread_args(
    const std::string &name,
    const code_function_call2t &call) const
  {
    const bool create = name == "pthread_create";
    // thrd_create takes no attributes, so its argument comes one earlier.
    if (create && !is_value_arg(call.operands.back()))
      return reject("a thread argument that may point to a local");
    // The model returns ESRCH for a thread that has ended, which it reads
    // from bookkeeping that symex renames in its own thread order.
    if (name == "pthread_detach" && !is_nil_expr(call.ret))
      return reject("using the result of " + callee_name(call));
    // The model's key count, and the lock field its mutex destroy check
    // reads, are renamed in symex's thread order, so a thread that symex runs
    // first would not see another thread's change.
    if (!in_main && main_only.count(name))
      return reject("a call to " + name + " outside main");
    // Symex ends a thread at pthread_exit, or at a cancellation, without the
    // model's destructor run.
    if (
      name == "pthread_key_create" && calls_exit &&
      !is_null(call.operands.at(1)))
      return reject(
        "a key destructor in a program that calls pthread_exit or "
        "pthread_cancel");
    if (
      name == "pthread_mutexattr_settype" &&
      !is_constant_int2t(strip_typecasts(call.operands.at(1))))
      return reject("a mutex kind that is not a constant");
    return true;
  }

  /// The model's pop asserts a flag that any thread's push sets, and symex
  /// renames it in its own thread order, so each pop must follow a push of
  /// its own function, as POSIX's pairing in one lexical scope ensures.
  /// Symex ends a thread at pthread_exit without the model's handler run.
  bool check_cleanup_calls(const goto_functiont &fn) const
  {
    int pushed = 0;
    for (const auto &instruction : fn.body.instructions)
    {
      if (!instruction.is_function_call())
        continue;
      const std::string name =
        pthread_name(to_code_function_call2t(instruction.code));
      if (name == "pthread_cleanup_push" && calls_exit)
        return reject(
          "a cleanup handler in a program that calls pthread_exit or "
          "pthread_cancel",
          &instruction.location);
      if (name == "pthread_cleanup_push")
        ++pushed;
      else if (name == "pthread_cleanup_pop" && --pushed < 0)
        return reject(
          "a pthread_cleanup_pop without a pthread_cleanup_push before it in "
          "its function",
          &instruction.location);
    }
    return true;
  }

  void scan_calls(const goto_functionst &goto_functions)
  {
    for (const auto &[name, fn] : goto_functions.function_map)
      for (const auto &instruction : fn.body.instructions)
      {
        if (!instruction.is_function_call())
          continue;
        const code_function_call2t &call =
          to_code_function_call2t(instruction.code);
        const std::string callee = callee_name(call);
        if (
          is_partial_order_user_function(name, fn) &&
          (pthread_name(call) == "pthread_exit" ||
           pthread_name(call) == "pthread_cancel"))
          calls_exit = true;
        if (callee == "pthread_mutex_destroy_check")
          main_only.insert({callee, "pthread_mutex_init"});
      }
  }

  /// The thread receives the argument's value at the spawn. A pointer to a
  /// local would let it read the local's value at the end of its owner's run.
  /// Symex checks a pointer's targets at the spawn.
  bool is_value_arg(expr2tc arg) const
  {
    while (is_typecast2t(arg))
      arg = to_typecast2t(arg).from;
    if (is_address_of2t(arg))
    {
      const expr2tc obj = root_of_part(to_address_of2t(arg).ptr_obj);
      if (is_symbol2t(obj) && shared_locals.count(to_symbol2t(obj).thename))
        return true;
      // A part of a pointer's target: symex checks the targets at the spawn.
      return is_dereference2t(obj) || is_shared_address(arg);
    }
    return is_pointer_type(arg->type) || !has_pointer(arg);
  }

  static bool has_pointer(const expr2tc &e)
  {
    if (is_pointer_type(e->type) || is_address_of2t(e))
      return true;
    bool found = false;
    e->foreach_operand(
      [&found](const expr2tc &op) { found = found || has_pointer(op); });
    return found;
  }

  bool check_expr(const expr2tc &e) const
  {
    if (is_nil_expr(e))
      return true;

    // Symex resolves the pointer to the global, or to an element or field of
    // one, when it is locked.
    if (
      is_address_of2t(e) && is_mutex_type(to_address_of2t(e).ptr_obj->type) &&
      is_symbol2t(root_of(e)))
      return check_indices(to_address_of2t(e).ptr_obj);

    if (is_symbol2t(e) && !check_symbol(e))
      return false;

    bool ok = true;
    e->foreach_operand([this, &ok](const expr2tc &op) {
      if (ok)
        ok = check_expr(op);
    });
    return ok;
  }

  /// Checks the indices that locate \p part, not the object they index.
  bool check_indices(const expr2tc &part) const
  {
    if (is_index2t(part))
      return check_expr(to_index2t(part).index) &&
             check_indices(to_index2t(part).source_value);
    return !is_member2t(part) || check_indices(to_member2t(part).source_value);
  }

  /// Global initialisers run in __ESBMC_main, which the walk over user
  /// functions skips (#11234).
  bool check_initialisers(const goto_functionst &goto_functions)
  {
    for (const auto &[name, fn] : goto_functions.function_map)
    {
      if (is_partial_order_user_function(name, fn))
        continue;
      for (const auto &instruction : fn.body.instructions)
      {
        if (!instruction.is_assign())
          continue;
        const code_assign2t &assign = to_code_assign2t(instruction.code);
        where = &instruction.location;
        const expr2tc root = root_of_part(assign.target);
        if (
          is_symbol2t(root) && is_shared(to_symbol2t(root)) &&
          !check_function_addresses(assign.source))
          return false;
      }
    }
    return true;
  }

  bool check_function_addresses(const expr2tc &e) const
  {
    if (is_nil_expr(e))
      return true;
    if (is_symbol2t(e) && is_code_type(e->type))
      return check_symbol(e);
    bool ok = true;
    e->foreach_operand([this, &ok](const expr2tc &op) {
      ok = ok && check_function_addresses(op);
    });
    return ok;
  }

  bool check_symbol(const expr2tc &e) const
  {
    const symbol2t &sym = to_symbol2t(e);
    if (const std::string state = scheduler_state_name(sym); !state.empty())
      return reject("the scheduler state " + state);
    // Symex records a sync call's events by its callee's name, which a call
    // through a pointer does not give.
    if (is_code_type(e->type) && !may_be_called_through_pointer(sym.thename))
    {
      const std::string name = sym.thename.as_string();
      return reject(
        "taking the address of " +
        (name.starts_with(fn_prefix) ? name.substr(fn_prefix.size()) : name));
    }

    if (!is_shared(sym))
      return true;
    if (!is_partial_order_global_type(e->type))
      return reject(
        "a global that is not a scalar or an array or struct of them");
    return true;
  }

  /// A call through a pointer skips a target without a body, as an extern
  /// function a driver's struct of callbacks names is.
  bool may_be_called_through_pointer(const irep_idt &name) const
  {
    auto it = functions->function_map.find(name);
    return it == functions->function_map.end() || !it->second.body_available ||
           is_partial_order_user_function(name, it->second);
  }

  bool is_shared(const symbol2t &sym) const
  {
    return is_partial_order_global(ns, sym.thename);
  }

  static expr2tc root_of(const expr2tc &address)
  {
    return root_of_part(to_address_of2t(address).ptr_obj);
  }

  bool is_shared_address(const expr2tc &e) const
  {
    return is_global_address(ns, e);
  }
};
} // namespace

bool is_mutex_type(const type2tc &t)
{
  const std::string name = is_struct_type(t) || is_union_type(t)
                             ? struct_union_name(t).as_string()
                             : "";
  return name.find("pthread_mutex_t") != std::string::npos ||
         name.find("pthread_spinlock_t") != std::string::npos ||
         name.find("pthread_rwlock_t") != std::string::npos;
}

/// glibc's pthread_cond_t is a union, the operational model's a struct.
static bool is_cond_type(const type2tc &t)
{
  return (is_struct_type(t) || is_union_type(t)) &&
         struct_union_name(t).as_string().find("pthread_cond_t") !=
           std::string::npos;
}

static bool is_lock_type(const type2tc &t)
{
  if (is_array_type(t))
    return is_lock_type(to_array_type(t).subtype);
  return is_mutex_type(t) || is_cond_type(t);
}

bool is_partial_order_type(const type2tc &t, bool locks, bool pointers)
{
  if (pointers && is_pointer_type(t))
    return true;
  if (is_array_type(t))
    return is_partial_order_type(to_array_type(t).subtype, locks, pointers);
  // The operational model's sync objects are ordered by LOCK and UNLOCK
  // events, not by their fields. In a global struct they are fields, or
  // arrays of them, that only the model writes, and a lock names its own
  // object (#10990). A barrier is ordered by its fields, as a sem_t is.
  // glibc's sem_t and pthread_barrier_t are unions, which the model reads as
  // its own structs.
  if (is_structure_type(t))
  {
    const std::string name = struct_union_name(t).as_string();
    const std::vector<type2tc> members = struct_union_members(t);
    return (name.find("pthread_") == std::string::npos ||
            name.find("pthread_barrier_t") != std::string::npos) &&
           std::all_of(
             members.begin(),
             members.end(),
             [locks, pointers](const type2tc &m) {
               return is_partial_order_type(m, locks, pointers) ||
                      (locks && is_lock_type(m));
             });
  }
  return is_bv_type(t) || is_bool_type(t) || is_fixedbv_type(t) ||
         is_floatbv_type(t);
}

bool is_partial_order_global_type(const type2tc &t)
{
  return is_pointer_type(t) || is_partial_order_type(t, true, true);
}

std::vector<expr2tc> partial_order_pointers_in(const expr2tc &object)
{
  if (is_pointer_type(object->type))
    return {object};
  // Value sets keep one entry for all of an array's elements.
  if (is_array_type(object->type))
    return partial_order_pointers_in(
      index2tc(to_array_type(object->type).subtype, object, gen_ulong(0)));
  std::vector<expr2tc> pointers;
  if (!is_structure_type(object->type))
    return pointers;
  const std::vector<type2tc> members = struct_union_members(object->type);
  const std::vector<irep_idt> names = struct_union_member_names(object->type);
  for (size_t i = 0; i < members.size(); ++i)
  {
    const std::vector<expr2tc> inner =
      partial_order_pointers_in(member2tc(members[i], object, names[i]));
    pointers.insert(pointers.end(), inner.begin(), inner.end());
  }
  return pointers;
}

irep_idt partial_order_pointer_name(const expr2tc &pointer)
{
  if (is_symbol2t(pointer))
    return to_symbol2t(pointer).thename;
  if (is_index2t(pointer))
    return partial_order_pointer_name(to_index2t(pointer).source_value)
             .as_string() +
           "[]";
  const member2t &m = to_member2t(pointer);
  return partial_order_pointer_name(m.source_value).as_string() + "." +
         m.member.as_string();
}

std::map<irep_idt, std::vector<expr2tc>> partial_order_pointer_values(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  std::map<irep_idt, std::vector<expr2tc>> values;
  each_pointer_assignment(
    goto_functions,
    ns,
    [&](const irep_idt &name, const expr2tc &value, const locationt &) {
      const expr2tc v = strip_typecasts(value);
      if (is_null(v) || is_global_address(ns, v) || is_unknown2t(v))
        values[name].push_back(value);
    });
  return values;
}

std::set<irep_idt> partial_order_shared_locals(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  return thread_arg_flowt(goto_functions, ns).locals();
}

std::set<irep_idt> partial_order_constant_globals(
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  std::set<irep_idt> read, changed;
  std::function<void(const expr2tc &, bool)> walk =
    [&](const expr2tc &e, bool address_taken) {
      if (is_nil_expr(e))
        return;
      if (
        is_symbol2t(e) && is_number_type(e->type) &&
        is_partial_order_global(ns, to_symbol2t(e).thename))
        (address_taken ? changed : read).insert(to_symbol2t(e).thename);
      address_taken = address_taken || is_address_of2t(e);
      e->foreach_operand([&](const expr2tc &op) { walk(op, address_taken); });
    };
  for (const auto &[name, fn] : goto_functions.function_map)
    for (const auto &instruction : fn.body.instructions)
    {
      walk(instruction.guard, false);
      walk(instruction.code, false);
      expr2tc lhs;
      if (instruction.is_assign())
        lhs = to_code_assign2t(instruction.code).target;
      else if (instruction.is_function_call())
        lhs = to_code_function_call2t(instruction.code).ret;
      // __ESBMC_main assigns the initialisers before it calls main.
      if (
        name != goto_functions.main_id() && !is_nil_expr(lhs) &&
        is_symbol2t(strip_typecasts(lhs)))
        changed.insert(to_symbol2t(strip_typecasts(lhs)).thename);
    }
  std::set<irep_idt> constants;
  std::set_difference(
    read.begin(),
    read.end(),
    changed.begin(),
    changed.end(),
    std::inserter(constants, constants.end()));
  return constants;
}

bool partial_order_cancels(const goto_functionst &goto_functions)
{
  for (const auto &[name, fn] : goto_functions.function_map)
    if (is_partial_order_user_function(name, fn))
      for (const auto &instruction : fn.body.instructions)
        if (
          instruction.is_function_call() &&
          callee_name(to_code_function_call2t(instruction.code)) ==
            "pthread_cancel")
          return true;
  return false;
}

bool is_partial_order_global(const namespacet &ns, const irep_idt &name)
{
  const std::string id = name.as_string();
  // argc' is never written after the entry point and sizes argv's type, so a
  // fresh name per read would give argv' one type, and one object, per read
  // (#11409).
  if (
    id.find("__ESBMC") != std::string::npos ||
    id.find("pthread_lib") != std::string::npos || id == "argc'")
    return false;
  // argc' and envp_size' are never assigned; argv' and envp' are excluded by
  // type and unreachable from other threads under the scope check (#11409).
  if (id == "argc'" || id == "argv'" || id == "envp'" || id == "envp_size'")
    return false;
  const symbolt *symbol = ns.lookup(name);
  return symbol && symbol->static_lifetime && !symbol->is_thread_local &&
         !is_code_type(migrate_symbol_type(*symbol)) &&
         !file_operations::is_bundled_source(
           symbol->location.get_file().as_string());
}

bool partial_order_in_scope(
  const goto_functionst &goto_functions,
  const namespacet &ns,
  bool deadlocks)
{
  return scope_checkt(ns, deadlocks).check(goto_functions);
}

bool is_partial_order_user_function(
  const irep_idt &name,
  const goto_functiont &fn)
{
  return fn.body_available && !fn.body.hide &&
         name.as_string().find("__ESBMC") == std::string::npos &&
         !fn.body.instructions.empty() &&
         !file_operations::is_bundled_source(
           fn.body.instructions.front().location.get_file().as_string());
}
