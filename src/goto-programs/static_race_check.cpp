#include <goto-programs/static_race_check.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <util/base/filesystem.h>

#include <map>
#include <optional>
#include <set>
#include <vector>

namespace
{
using instructiont = goto_programt::instructiont;
using const_targett = goto_programt::const_targett;

const irep_idt main_id = "c:@F@main";
const std::string atomic_lock = "<atomic>";

std::string callee_name(const code_function_call2t &call)
{
  const std::string name = to_symbol2t(call.function).thename.as_string();
  return name.starts_with("c:@F@") ? name.substr(5) : name;
}

bool is_null(const expr2tc &e)
{
  const expr2tc v = strip_typecasts(e);
  return (is_constant_int2t(v) && to_constant_int2t(v).value.is_zero()) ||
         (is_symbol2t(v) && to_symbol2t(v).thename == "NULL");
}

/// A string literal, which clang passes as &"x"[0].
bool is_string_literal(const expr2tc &e)
{
  expr2tc v = strip_typecasts(e);
  if (is_address_of2t(v))
    v = to_address_of2t(v).ptr_obj;
  if (is_index2t(v))
    v = to_index2t(v).source_value;
  return is_constant_string2t(v);
}

/// The routine a pthread_create call starts, if it names one.
expr2tc start_routine(const code_function_call2t &call)
{
  const expr2tc start = strip_typecasts(call.operands[2]);
  const expr2tc routine =
    is_address_of2t(start) ? to_address_of2t(start).ptr_obj : start;
  return is_symbol2t(routine) ? routine : expr2tc();
}

/// Calls \p f on the variable at the root of every address taken in \p e.
template <typename F>
void each_address_root(const expr2tc &e, F f)
{
  if (is_nil_expr(e))
    return;
  if (is_address_of2t(e))
  {
    const expr2tc root = root_symbol(to_address_of2t(e).ptr_obj);
    if (!is_nil_expr(root))
      f(to_symbol2t(root).thename);
  }
  e->foreach_operand([&](const expr2tc &op) { each_address_root(op, f); });
}

/// A name for the object \p e denotes when it is fixed: a variable, or a
/// member or constant index of one. Empty otherwise.
std::string constant_path(const expr2tc &e)
{
  if (is_symbol2t(e))
    return to_symbol2t(e).thename.as_string();
  if (is_member2t(e))
  {
    const std::string base = constant_path(to_member2t(e).source_value);
    return base.empty() ? "" : base + "." + to_member2t(e).member.as_string();
  }
  if (is_index2t(e) && is_constant_int2t(to_index2t(e).index))
  {
    const std::string base = constant_path(to_index2t(e).source_value);
    return base.empty()
             ? ""
             : base + "[" +
                 integer2string(to_constant_int2t(to_index2t(e).index).value) +
                 "]";
  }
  return "";
}

/// What a pointer may point to: shared objects by name and, when all of its
/// values agree on one constant address, that address (a lock's name).
struct targetst
{
  std::set<std::string> objects;
  bool unknown = false;
  /// It may point to an automatic variable of the running thread. Such a
  /// variable is in no race: its address reaches no other thread unnoticed,
  /// since a pthread_create argument and a load from memory are unknown.
  bool local = false;
  /// nullopt: no value yet; "" : values disagree or are not constant.
  std::optional<std::string> exact;

  bool add(const targetst &other)
  {
    const targetst before = *this;
    objects.insert(other.objects.begin(), other.objects.end());
    unknown = unknown || other.unknown;
    local = local || other.local;
    if (other.exact)
      exact = (!exact || *exact == *other.exact) ? other.exact : "";
    return objects != before.objects || unknown != before.unknown ||
           local != before.local || exact != before.exact;
  }
};

/// Must-held locks and, in main, the creation sites that may be running.
struct statet
{
  bool reached = false;
  std::set<std::string> locks;
  std::set<unsigned> alive;

  /// Meet: a lock held on every path, a thread alive on some path.
  bool merge(const statet &other)
  {
    if (!other.reached)
      return false;
    if (!reached)
    {
      *this = other;
      return true;
    }
    const statet before = *this;
    std::erase_if(
      locks, [&](const std::string &l) { return other.locks.count(l) == 0; });
    alive.insert(other.alive.begin(), other.alive.end());
    return locks != before.locks || alive != before.alive;
  }
};

/// A lock taken through a pointer with no constant target, named by that
/// pointer, which no assignment changes. It lets the same pointer's unlock
/// release it, and protects nothing: another thread's pointer may differ.
std::string own_lock(const irep_idt &pointer)
{
  return "?" + pointer.as_string();
}

bool is_own_lock(const std::string &lock)
{
  return lock.starts_with("?");
}

/// \p s without its own locks, whose pointers mean nothing in another
/// activation.
statet without_own_locks(statet s)
{
  std::erase_if(s.locks, is_own_lock);
  return s;
}

struct accesst
{
  std::string object;
  bool write;
  std::set<std::string> locks;
  /// 0 is main; site i runs in context i + 1.
  unsigned context;
  std::set<unsigned> alive;
  const locationt *where;
};

struct sitet
{
  irep_idt start;
  bool multi = false;
  /// main's local that names the thread at its join; empty if none does.
  irep_idt tid;
  std::set<unsigned> alive_at_create;
  const instructiont *create = nullptr;
};

bool is_lock(const std::string &name)
{
  static const std::set<std::string> locks{
    "pthread_mutex_lock",
    "pthread_mutex_lock_noassert",
    "pthread_mutex_lock_check",
    "pthread_spin_lock",
    "pthread_spin_lock_check",
    "pthread_rwlock_wrlock",
    "pthread_rwlock_wrlock_check"};
  return locks.count(name) != 0;
}

bool is_unlock(const std::string &name)
{
  static const std::set<std::string> unlocks{
    "pthread_mutex_unlock",
    "pthread_mutex_unlock_noassert",
    "pthread_mutex_unlock_check",
    "pthread_spin_unlock",
    "pthread_rwlock_unlock"};
  return unlocks.count(name) != 0;
}

bool is_join(const std::string &name)
{
  return name == "pthread_join" || name == "pthread_join_noswitch" ||
         name == "pthread_join_switch";
}

/// Calls that order or block threads without touching user data. Ignoring
/// the order they add only keeps races the check would otherwise rule out,
/// and a trylock or read lock is never counted as held.
bool is_neutral_thread_call(const std::string &name)
{
  static const std::set<std::string> neutral{
    "pthread_mutex_init",
    "pthread_mutex_destroy",
    "pthread_mutex_trylock",
    "pthread_spin_init",
    "pthread_spin_destroy",
    "pthread_spin_trylock",
    "pthread_rwlock_init",
    "pthread_rwlock_destroy",
    "pthread_rwlock_rdlock",
    "pthread_rwlock_rdlock_check",
    "pthread_rwlock_tryrdlock",
    "pthread_rwlock_trywrlock",
    "pthread_cond_init",
    "pthread_cond_destroy",
    "pthread_cond_signal",
    "pthread_cond_broadcast",
    "pthread_cond_wait",
    "pthread_cond_wait_nocheck",
    "pthread_cond_wait_check",
    "pthread_self",
    "pthread_equal",
    "pthread_yield",
    "sched_yield",
    "__ESBMC_yield",
    "sem_init",
    "sem_destroy",
    "sem_post",
    "sem_wait",
    "sem_wait_nocheck",
    "sem_trywait"};
  return neutral.count(name) != 0 || name.starts_with("pthread_attr_") ||
         name.starts_with("pthread_mutexattr_");
}

bool ends_path(const std::string &name)
{
  return name == "pthread_exit" || name == "abort" || name == "exit" ||
         name == "_Exit";
}

bool is_unsupported_thread_call(const std::string &name)
{
  for (const char *prefix : {"pthread_", "sem_", "thrd_", "mtx_", "cnd_"})
    if (name.starts_with(prefix))
      return true;
  return name == "call_once" || name.starts_with("__ESBMC_spawn") ||
         name.starts_with("__ESBMC_switch");
}

/// How many arguments the check reads from a call of \p name.
std::size_t required_arguments(const std::string &name)
{
  if (name == "pthread_create")
    return 4;
  return is_join(name) || is_lock(name) || is_unlock(name) ? 1 : 0;
}

/// \p i's call when it calls a function by name, else null.
const code_function_call2t *direct_call(const instructiont &i)
{
  if (
    !i.is_function_call() ||
    !is_symbol2t(to_code_function_call2t(i.code).function))
    return nullptr;
  return &to_code_function_call2t(i.code);
}

/// The variable at the root of what \p i assigns; empty if none.
irep_idt assigned_variable(const instructiont &i)
{
  expr2tc lhs;
  if (i.is_assign())
    lhs = to_code_assign2t(i.code).target;
  else if (i.is_function_call())
    lhs = to_code_function_call2t(i.code).ret;
  const expr2tc root = is_nil_expr(lhs) ? expr2tc() : root_symbol(lhs);
  return is_nil_expr(root) ? irep_idt() : to_symbol2t(root).thename;
}

/// Calls \p f on every variable whose address \p i takes.
template <typename F>
void each_address_taken(const instructiont &i, F f)
{
  each_address_root(i.code, f);
  each_address_root(i.guard, f);
}

/// The location numbers inside a loop of \p body.
std::set<unsigned> loop_locations(const goto_programt::instructionst &body)
{
  std::set<unsigned> looping;
  for (const instructiont &i : body)
    if (i.is_backwards_goto())
      for (const auto &t : i.targets)
        for (unsigned n = t->location_number; n <= i.location_number; n++)
          looping.insert(n);
  return looping;
}

/// Whether nothing in \p body but \p site's creation writes its id: the
/// declaration's nondet value before it is the only other assignment.
bool owns_tid(const sitet &site, const goto_programt::instructionst &body)
{
  bool own = true;
  for (const instructiont &i : body)
  {
    if (&i == site.create)
      continue;
    const bool declaration = i.is_assign() &&
                             is_sideeffect2t(to_code_assign2t(i.code).source) &&
                             i.location_number < site.create->location_number;
    if (!declaration && assigned_variable(i) == site.tid)
      return false;
    each_address_taken(
      i, [&](const irep_idt &name) { own = own && name != site.tid; });
  }
  return own;
}

/// \p value without pointer arithmetic; \p offset tells whether it had any.
expr2tc strip_offset(const expr2tc &value, bool &offset)
{
  expr2tc v = strip_typecasts(value);
  while ((is_add2t(v) || is_sub2t(v)) && is_pointer_type(v->type))
  {
    offset = true;
    const expr2tc &side1 =
      is_add2t(v) ? to_add2t(v).side_1 : to_sub2t(v).side_1;
    const expr2tc &side2 =
      is_add2t(v) ? to_add2t(v).side_2 : to_sub2t(v).side_2;
    v = strip_typecasts(is_pointer_type(side1->type) ? side1 : side2);
  }
  return v;
}

/// One context's dataflow: the state before each instruction, and each
/// function's state on return with the calls that return to.
struct flowt
{
  unsigned context;
  std::map<const instructiont *, statet> in;
  std::map<irep_idt, statet> exit_state;
  std::map<
    irep_idt,
    std::map<const instructiont *, std::pair<irep_idt, const_targett>>>
    callers;
  std::set<irep_idt> visited;
  std::vector<std::pair<irep_idt, const_targett>> work;

  void reach(const irep_idt &f, const_targett t, const statet &s)
  {
    if (in[&*t].merge(s))
      work.emplace_back(f, t);
  }
};

class checkert
{
public:
  checkert(const goto_functionst &goto_functions, const namespacet &ns)
    : functions(goto_functions.function_map), ns(ns)
  {
  }

  static_race_resultt run();

private:
  const goto_functionst::function_mapt &functions;
  const namespacet &ns;
  std::optional<std::string> unknown;

  std::vector<sitet> sites;
  std::map<const instructiont *, unsigned> site_at;
  /// What each pointer parameter and automatic pointer variable may point to.
  std::map<irep_idt, targetst> pointer_targets;
  /// Variables assigned anywhere, or whose address is taken anywhere.
  std::set<irep_idt> written;
  std::set<irep_idt> address_taken;
  /// The locks a function, or a function it calls, may release.
  std::map<irep_idt, std::set<std::string>> releases;
  std::vector<accesst> accesses;

  /// Records the first reason the check cannot decide; always false.
  bool give_up(const std::string &why, const locationt &where)
  {
    const std::string at = where.as_string();
    if (!unknown)
      unknown = at.empty() ? why : why + " at " + at;
    return false;
  }

  const goto_functiont *user_function(const irep_idt &id) const
  {
    auto it = functions.find(id);
    if (it == functions.end())
      return nullptr;
    const goto_functiont &fn = it->second;
    if (
      !fn.body_available || fn.body.hide || fn.body.instructions.empty() ||
      id.as_string().find("__ESBMC") != std::string::npos ||
      file_operations::is_bundled_source(
        fn.body.instructions.front().location.get_file().as_string()))
      return nullptr;
    return &fn;
  }

  bool is_shared(const expr2tc &sym) const
  {
    const std::string name = to_symbol2t(sym).thename.as_string();
    if (name.find("__ESBMC") != std::string::npos)
      return false;
    const symbolt *symbol = ns.lookup(to_symbol2t(sym).thename);
    return symbol && symbol->static_lifetime && !symbol->is_thread_local &&
           !is_code_type(migrate_symbol_type(*symbol)) &&
           !symbol->get_type().get_bool("#atomic") &&
           !file_operations::is_bundled_source(
             symbol->location.get_file().as_string());
  }

  targetst address_targets(const expr2tc &value) const;
  targetst object_targets(const expr2tc &obj, bool offset) const;
  std::string lock_name(const expr2tc &pointer) const;
  void find_written();
  void find_releases();
  void bind_pointers();
  bool bind_assignment(const instructiont &i);
  bool bind_arguments(const instructiont &i);
  bool find_sites();
  bool find_sites_in(const irep_idt &id, bool multi);
  bool
  add_site(const instructiont &i, const code_function_call2t &call, bool multi);
  void name_joined_threads();
  std::map<irep_idt, bool> functions_main_runs() const;
  std::set<irep_idt> functions_creating_threads() const;
  void analyse(unsigned context, const irep_idt &root);
  bool transfer(flowt &flow, const irep_idt &f, const_targett t, statet &s);
  bool
  transfer_call(flowt &flow, const irep_idt &f, const_targett t, statet &s);
  bool start_thread(unsigned context, const_targett t, statet &s);
  void join_thread(
    unsigned context,
    const irep_idt &f,
    const code_function_call2t &call,
    statet &s) const;
  bool take_or_release(
    const std::string &name,
    const code_function_call2t &call,
    const locationt &where,
    statet &s);
  void call_user(
    flowt &flow,
    const irep_idt &f,
    const_targett t,
    const irep_idt &callee,
    statet &s);
  bool library_call(
    const std::string &name,
    const code_function_call2t &call,
    const locationt &where);
  void
  successors(flowt &flow, const irep_idt &f, const_targett t, const statet &s)
    const;
  void collect(
    unsigned context,
    const goto_programt::instructionst &body,
    const std::map<const instructiont *, statet> &in);
  void collect_call(unsigned context, const instructiont &i, const statet &s);
  void access(
    const expr2tc &e,
    bool write,
    const statet &s,
    unsigned context,
    const locationt &where);
  void reads(
    const expr2tc &e,
    const statet &s,
    unsigned context,
    const locationt &where);
  void written_by_library(
    const expr2tc &pointer,
    const statet &s,
    unsigned context,
    const locationt &where);
  void through_pointer(
    const expr2tc &pointer,
    bool write,
    const statet &s,
    unsigned context,
    const locationt &where);
  bool concurrent(const accesst &a, const accesst &b) const;
  void check_pairs();
  void
  check_pair(const std::string &object, const accesst &a, const accesst &b);
};

/// What \p value, an argument or a dereferenced pointer, may point to.
targetst checkert::address_targets(const expr2tc &value) const
{
  bool offset = false;
  const expr2tc v = strip_offset(value, offset);
  if (is_null(v))
    return targetst();
  if (is_address_of2t(v))
    return object_targets(to_address_of2t(v).ptr_obj, offset);
  auto it = is_symbol2t(v) ? pointer_targets.find(to_symbol2t(v).thename)
                           : pointer_targets.end();
  targetst t;
  if (it == pointer_targets.end())
    t.unknown = true;
  else
  {
    t = it->second;
    if (offset)
      t.exact = "";
  }
  return t;
}

targetst checkert::object_targets(const expr2tc &obj, bool offset) const
{
  targetst t;
  const expr2tc root = root_symbol(obj);
  const symbolt *symbol =
    is_nil_expr(root) ? nullptr : ns.lookup(to_symbol2t(root).thename);
  // A thread-local's address names a different object in each thread, and an
  // _Atomic object reached through a plain pointer is accessed non-atomically.
  if (
    !symbol || symbol->is_thread_local ||
    symbol->get_type().get_bool("#atomic"))
  {
    t.unknown = true;
    return t;
  }
  // A local's address names a different object in each activation.
  if (!symbol->static_lifetime)
  {
    t.local = true;
    t.exact = "";
    return t;
  }
  if (is_shared(root))
    t.objects.insert(to_symbol2t(root).thename.as_string());
  t.exact = offset ? "" : constant_path(obj);
  return t;
}

/// The lock \p pointer names: its constant target or, failing that, its own
/// lock; empty when it has neither.
std::string checkert::lock_name(const expr2tc &pointer) const
{
  const targetst lock = address_targets(pointer);
  if (!lock.unknown && lock.exact && !lock.exact->empty())
    return *lock.exact;
  const expr2tc p = strip_typecasts(pointer);
  return is_symbol2t(p) && !written.count(to_symbol2t(p).thename)
           ? own_lock(to_symbol2t(p).thename)
           : "";
}

void checkert::find_written()
{
  for (const auto &[id, fn] : functions)
  {
    if (!user_function(id))
      continue;
    for (const instructiont &i : fn.body.instructions)
    {
      const irep_idt lhs = assigned_variable(i);
      if (!lhs.empty())
        written.insert(lhs);
      each_address_taken(i, [&](const irep_idt &name) {
        written.insert(name);
        address_taken.insert(name);
      });
    }
  }
}

void checkert::find_releases()
{
  std::map<irep_idt, std::set<irep_idt>> calls;
  for (const auto &[id, fn] : functions)
  {
    if (!user_function(id))
      continue;
    for (const instructiont &i : fn.body.instructions)
    {
      if (i.is_atomic_end())
        releases[id].insert(atomic_lock);
      const code_function_call2t *call = direct_call(i);
      if (!call)
        continue;
      if (is_unlock(callee_name(*call)) && !call->operands.empty())
      {
        const targetst lock = address_targets(call->operands[0]);
        if (lock.exact && !lock.exact->empty())
          releases[id].insert(*lock.exact);
      }
      calls[id].insert(to_symbol2t(call->function).thename);
    }
  }
  bool changed = true;
  while (changed)
  {
    changed = false;
    for (const auto &[caller, callees] : calls)
      for (const irep_idt &callee : callees)
        for (const std::string &lock : std::set<std::string>(releases[callee]))
          changed |= releases[caller].insert(lock).second;
  }
}

/// Adds what \p i assigns to an automatic pointer variable to its targets.
bool checkert::bind_assignment(const instructiont &i)
{
  const irep_idt name = assigned_variable(i);
  const symbolt *symbol = name.empty() ? nullptr : ns.lookup(name);
  if (
    !symbol || symbol->static_lifetime ||
    !is_pointer_type(migrate_symbol_type(*symbol)))
    return false;
  targetst t;
  t.unknown = !i.is_assign() || !is_symbol2t(to_code_assign2t(i.code).target) ||
              address_taken.count(name) != 0;
  if (!t.unknown)
    t = address_targets(to_code_assign2t(i.code).source);
  return pointer_targets[name].add(t);
}

/// Adds the arguments of \p i, a call or a pthread_create, to the targets of
/// the parameters that receive them.
bool checkert::bind_arguments(const instructiont &i)
{
  const code_function_call2t *call = direct_call(i);
  if (!call)
    return false;
  irep_idt callee = to_symbol2t(call->function).thename;
  std::vector<expr2tc> args = call->operands;
  // run() binds only once every creation is a site.
  const bool creates = callee_name(*call) == "pthread_create";
  if (creates)
  {
    callee = sites[site_at.at(&i)].start;
    args = {args[3]};
  }
  const goto_functiont *target = user_function(callee);
  if (!target)
    return false;
  const code_type2t &type = to_code_type(target->type);
  const auto &names = type.argument_names;
  bool changed = false;
  for (std::size_t k = 0; k < names.size() && k < args.size(); k++)
  {
    if (!is_pointer_type(type.arguments[k]))
      continue;
    targetst t = address_targets(args[k]);
    if (address_taken.count(names[k]) || (creates && t.local))
      t.unknown = true;
    changed |= pointer_targets[names[k]].add(t);
  }
  return changed;
}

/// A pointer parameter's targets are those of every argument it receives, a
/// start routine's from its pthread_create, and an automatic pointer's are
/// those of every value assigned to it. A pointer whose address is taken, or
/// that nothing here gives a value, has no known targets.
void checkert::bind_pointers()
{
  // main's own arguments come from outside the program.
  for (const irep_idt &name :
       to_code_type(user_function(main_id)->type).argument_names)
    pointer_targets[name].unknown = true;

  bool changed = true;
  while (changed)
  {
    changed = false;
    for (const auto &[id, fn] : functions)
    {
      if (!user_function(id))
        continue;
      for (const instructiont &i : fn.body.instructions)
      {
        changed |= bind_assignment(i);
        changed |= bind_arguments(i);
      }
    }
  }
}

/// The functions main reaches by direct calls, each with whether it may run
/// more than once: called twice, or from a loop, a recursion or a function
/// that may itself run more than once.
std::map<irep_idt, bool> checkert::functions_main_runs() const
{
  std::map<irep_idt, bool> multi{{main_id, false}};
  std::map<irep_idt, const instructiont *> first_call;
  std::vector<irep_idt> work{main_id};
  while (!work.empty())
  {
    const irep_idt caller = work.back();
    work.pop_back();
    const auto &body = user_function(caller)->body.instructions;
    const std::set<unsigned> looping = loop_locations(body);
    for (const instructiont &i : body)
    {
      const code_function_call2t *call = direct_call(i);
      if (!call || !user_function(to_symbol2t(call->function).thename))
        continue;
      const irep_idt callee = to_symbol2t(call->function).thename;
      const auto [known, is_new] = multi.emplace(callee, false);
      const bool another = first_call.emplace(callee, &i).first->second != &i;
      const bool repeats = another || callee == main_id || multi.at(caller) ||
                           looping.count(i.location_number) != 0;
      if (is_new || (repeats && !known->second))
        work.push_back(callee);
      known->second = known->second || repeats;
    }
  }
  return multi;
}

/// The creation sites, all in functions main runs. A constructor also runs
/// before main, which the entry point does not show, and may call a function
/// main does not reach. So a creation in either, or a call there of a function
/// that creates a thread, is not decided.
bool checkert::find_sites()
{
  if (!user_function(main_id))
    return give_up("no main with a body", locationt());
  const std::map<irep_idt, bool> run_by_main = functions_main_runs();
  for (const auto &[id, multi] : run_by_main)
    if (!find_sites_in(id, multi))
      return false;
  const std::set<irep_idt> creators = functions_creating_threads();
  for (const irep_idt &id : creators)
    if (
      !run_by_main.count(id) ||
      ns.lookup(id)->get_type().get_bool("#runs_before_main"))
      return give_up(
        "a thread created outside main's own body and the functions it calls",
        user_function(id)->body.instructions.front().location);
  name_joined_threads();
  return true;
}

/// The user functions that create a thread, or call one that does.
std::set<irep_idt> checkert::functions_creating_threads() const
{
  std::set<irep_idt> creators;
  std::size_t before;
  do
  {
    before = creators.size();
    for (const auto &[id, fn] : functions)
    {
      if (!user_function(id))
        continue;
      for (const instructiont &i : fn.body.instructions)
      {
        const code_function_call2t *call = direct_call(i);
        if (!call)
          continue;
        const irep_idt callee = to_symbol2t(call->function).thename;
        // Where a call of main is reached, analyse() gives up on it.
        if (
          callee_name(*call) == "pthread_create" ||
          (callee != main_id && creators.count(callee)))
          creators.insert(id);
      }
    }
  } while (creators.size() != before);
  return creators;
}

/// The creation sites in the body of \p id. A site in a loop, or in a
/// function that may run more than once, may start any number of threads.
bool checkert::find_sites_in(const irep_idt &id, bool multi)
{
  const auto &body = user_function(id)->body.instructions;
  const std::set<unsigned> looping = loop_locations(body);
  for (const instructiont &i : body)
  {
    const code_function_call2t *call = direct_call(i);
    if (
      call && callee_name(*call) == "pthread_create" &&
      !add_site(i, *call, multi || looping.count(i.location_number) != 0))
      return false;
  }
  return true;
}

/// A join in main names one thread only if exactly one creation, in main's
/// own body, writes its id.
void checkert::name_joined_threads()
{
  const auto &body = user_function(main_id)->body.instructions;
  std::map<irep_idt, unsigned> tid_uses;
  for (const sitet &site : sites)
    tid_uses[site.tid]++;
  for (sitet &site : sites)
    if (!site.tid.empty() && (tid_uses[site.tid] != 1 || !owns_tid(site, body)))
      site.tid = irep_idt();
}

bool checkert::add_site(
  const instructiont &i,
  const code_function_call2t &call,
  bool multi)
{
  const expr2tc routine =
    call.operands.size() == 4 ? start_routine(call) : expr2tc();
  if (is_nil_expr(routine) || !user_function(to_symbol2t(routine).thename))
    return give_up(
      "a thread whose start routine is not a constant", i.location);
  sitet site;
  site.start = to_symbol2t(routine).thename;
  site.multi = multi;
  site.create = &i;
  const expr2tc id = strip_typecasts(call.operands[0]);
  if (is_address_of2t(id) && is_symbol2t(to_address_of2t(id).ptr_obj))
  {
    const irep_idt name = to_symbol2t(to_address_of2t(id).ptr_obj).thename;
    const symbolt *symbol = ns.lookup(name);
    if (symbol && !symbol->static_lifetime && !multi)
      site.tid = name;
  }
  site_at[&i] = sites.size();
  sites.push_back(site);
  return true;
}

/// A must-lockset and may-alive dataflow over the functions context
/// \p context reaches from \p root, merging the states of all call sites of
/// a function in this context.
void checkert::analyse(unsigned context, const irep_idt &root)
{
  flowt flow;
  flow.context = context;
  statet entry;
  entry.reached = true;
  flow.reach(root, user_function(root)->body.instructions.begin(), entry);

  while (!flow.work.empty() && !unknown)
  {
    auto [f, t] = flow.work.back();
    flow.work.pop_back();
    flow.visited.insert(f);
    statet s = flow.in[&*t];
    if (t->is_end_function())
    {
      if (flow.exit_state[f].merge(s))
        for (const auto &[at, call] : flow.callers[f])
          flow.work.push_back(call);
    }
    else if (transfer(flow, f, t, s))
      successors(flow, f, t, s);
  }

  if (unknown)
    return;
  for (const irep_idt &f : flow.visited)
    collect(context, user_function(f)->body.instructions, flow.in);
}

/// Applies \p t to \p s; false when no path goes on from \p t.
bool checkert::transfer(
  flowt &flow,
  const irep_idt &f,
  const_targett t,
  statet &s)
{
  if (t->is_atomic_begin())
    s.locks.insert(atomic_lock);
  else if (t->is_atomic_end())
    s.locks.erase(atomic_lock);
  else if (t->is_function_call())
    return transfer_call(flow, f, t, s);
  return true;
}

bool checkert::transfer_call(
  flowt &flow,
  const irep_idt &f,
  const_targett t,
  statet &s)
{
  const code_function_call2t &call = to_code_function_call2t(t->code);
  if (!is_symbol2t(call.function))
    return give_up("a call through a function pointer", t->location);
  const std::string name = callee_name(call);
  const irep_idt callee = to_symbol2t(call.function).thename;
  if (call.operands.size() < required_arguments(name))
    return give_up(name + " without its arguments", t->location);
  if (name == "pthread_create")
    return start_thread(flow.context, t, s);
  if (is_join(name))
    join_thread(flow.context, f, call, s);
  else if (is_lock(name) || is_unlock(name))
    return take_or_release(name, call, t->location, s);
  else if (ends_path(name))
    return false;
  else if (callee == main_id)
    return give_up("a call of main", t->location);
  else if (user_function(callee))
    call_user(flow, f, t, callee, s);
  else
    return library_call(name, call, t->location);
  return true;
}

bool checkert::start_thread(unsigned context, const_targett t, statet &s)
{
  auto site = site_at.find(&*t);
  if (context != 0 || site == site_at.end())
    return give_up(
      "a thread created outside main's own body and the functions it calls",
      t->location);
  sites[site->second].alive_at_create.insert(s.alive.begin(), s.alive.end());
  s.alive.insert(site->second);
  return true;
}

void checkert::join_thread(
  unsigned context,
  const irep_idt &f,
  const code_function_call2t &call,
  statet &s) const
{
  const expr2tc id = strip_typecasts(call.operands[0]);
  if (context != 0 || f != main_id || !is_symbol2t(id))
    return;
  for (unsigned k = 0; k < sites.size(); k++)
    if (!sites[k].tid.empty() && sites[k].tid == to_symbol2t(id).thename)
      s.alive.erase(k);
}

bool checkert::take_or_release(
  const std::string &name,
  const code_function_call2t &call,
  const locationt &where,
  statet &s)
{
  const std::string held = lock_name(call.operands[0]);
  if (is_lock(name))
  {
    if (!held.empty())
      s.locks.insert(held);
    return true;
  }
  // The model lets a thread release a mutex another thread holds.
  if (held.empty() || !s.locks.count(held))
    return give_up("an unlock of a mutex not known to be held", where);
  s.locks.erase(held);
  return true;
}

/// The caller keeps what the callee cannot release, and gains what the
/// callee holds on return from any call site's entry.
void checkert::call_user(
  flowt &flow,
  const irep_idt &f,
  const_targett t,
  const irep_idt &callee,
  statet &s)
{
  flow.reach(callee, user_function(callee)->body.instructions.begin(), s);
  flow.callers[callee].emplace(&*t, std::make_pair(f, t));
  const statet returned = without_own_locks(flow.exit_state[callee]);
  s.reached = returned.reached;
  for (const std::string &lock : releases[callee])
    s.locks.erase(lock);
  s.locks.insert(returned.locks.begin(), returned.locks.end());
  s.alive.insert(returned.alive.begin(), returned.alive.end());
}

/// A function without a body may run threads or write through its pointer
/// arguments, neither of which the check follows.
bool checkert::library_call(
  const std::string &name,
  const code_function_call2t &call,
  const locationt &where)
{
  if (is_neutral_thread_call(name))
    return true;
  if (is_unsupported_thread_call(name))
    return give_up("unsupported thread call " + name, where);
  for (const expr2tc &arg : call.operands)
    if (is_pointer_type(arg->type) && !is_null(arg) && !is_string_literal(arg))
      return give_up("a pointer passed to " + name, where);
  return true;
}

void checkert::successors(
  flowt &flow,
  const irep_idt &f,
  const_targett t,
  const statet &s) const
{
  if (t->is_goto())
    for (const auto &target : t->targets)
      flow.reach(f, target, s);
  const auto next = std::next(t);
  if (
    (!t->is_goto() || !is_true(t->guard)) &&
    next != user_function(f)->body.instructions.end())
    flow.reach(f, next, s);
}

void checkert::through_pointer(
  const expr2tc &pointer,
  bool write,
  const statet &s,
  unsigned context,
  const locationt &where)
{
  reads(pointer, s, context, where);
  const targetst t = address_targets(pointer);
  if (t.unknown)
  {
    give_up("a dereference of a pointer with unknown targets", where);
    return;
  }
  for (const std::string &object : t.objects)
    accesses.push_back({object, write, s.locks, context, s.alive, &where});
}

/// The thread library stores a thread's id at create and its result at join.
/// Into a local of the caller, that store is the caller's own.
void checkert::written_by_library(
  const expr2tc &pointer,
  const statet &s,
  unsigned context,
  const locationt &where)
{
  const expr2tc p = strip_typecasts(pointer);
  if (is_null(p))
    return;
  if (is_address_of2t(p))
  {
    const expr2tc root = root_symbol(to_address_of2t(p).ptr_obj);
    const symbolt *symbol =
      is_nil_expr(root) ? nullptr : ns.lookup(to_symbol2t(root).thename);
    if (symbol && !symbol->static_lifetime)
    {
      reads(p, s, context, where);
      return;
    }
  }
  through_pointer(p, true, s, context, where);
}

void checkert::access(
  const expr2tc &e,
  bool write,
  const statet &s,
  unsigned context,
  const locationt &where)
{
  if (is_symbol2t(e))
  {
    if (is_shared(e))
      accesses.push_back(
        {to_symbol2t(e).thename.as_string(),
         write,
         s.locks,
         context,
         s.alive,
         &where});
  }
  else if (is_typecast2t(e))
    access(to_typecast2t(e).from, write, s, context, where);
  else if (is_member2t(e))
    access(to_member2t(e).source_value, write, s, context, where);
  else if (is_index2t(e))
  {
    access(to_index2t(e).source_value, write, s, context, where);
    reads(to_index2t(e).index, s, context, where);
  }
  else if (is_dereference2t(e))
    through_pointer(to_dereference2t(e).value, write, s, context, where);
  else if (write)
    give_up("an assignment to an unsupported lvalue", where);
  else
    reads(e, s, context, where);
}

/// Records every shared object \p e reads. Taking an address reads nothing
/// but the indices and pointers on the way to the object.
void checkert::reads(
  const expr2tc &e,
  const statet &s,
  unsigned context,
  const locationt &where)
{
  if (is_nil_expr(e))
    return;
  if (is_symbol2t(e) || is_member2t(e) || is_index2t(e) || is_dereference2t(e))
  {
    access(e, false, s, context, where);
    return;
  }
  if (is_address_of2t(e))
  {
    expr2tc obj = to_address_of2t(e).ptr_obj;
    while (is_member2t(obj) || is_index2t(obj) || is_typecast2t(obj))
    {
      if (is_index2t(obj))
        reads(to_index2t(obj).index, s, context, where);
      obj = is_member2t(obj)  ? to_member2t(obj).source_value
            : is_index2t(obj) ? to_index2t(obj).source_value
                              : to_typecast2t(obj).from;
    }
    if (is_dereference2t(obj))
      reads(to_dereference2t(obj).value, s, context, where);
    return;
  }
  e->foreach_operand([&](const expr2tc &op) { reads(op, s, context, where); });
}

void checkert::collect(
  unsigned context,
  const goto_programt::instructionst &body,
  const std::map<const instructiont *, statet> &in)
{
  for (const instructiont &i : body)
  {
    auto it = in.find(&i);
    if (it == in.end() || !it->second.reached)
      continue;
    const statet &s = it->second;
    if (i.is_assign())
    {
      const code_assign2t &a = to_code_assign2t(i.code);
      access(a.target, true, s, context, i.location);
      reads(a.source, s, context, i.location);
    }
    else if (i.is_function_call())
      collect_call(context, i, s);
    else if (i.is_goto() || i.is_assume() || i.is_assert())
      reads(i.guard, s, context, i.location);
    else if (i.is_return() || i.is_other())
      reads(i.code, s, context, i.location);
  }
}

void checkert::collect_call(
  unsigned context,
  const instructiont &i,
  const statet &s)
{
  const code_function_call2t &call = to_code_function_call2t(i.code);
  const std::string name = callee_name(call);
  for (const expr2tc &arg : call.operands)
    reads(arg, s, context, i.location);
  // The new thread may run before the id and the result are stored.
  statet after = s;
  if (auto site = site_at.find(&i); site != site_at.end())
    after.alive.insert(site->second);
  if (!is_nil_expr(call.ret))
    access(call.ret, true, after, context, i.location);
  // The thread library writes the id and the joined thread's result.
  if (name == "pthread_create")
    written_by_library(call.operands[0], after, context, i.location);
  if (is_join(name) && call.operands.size() > 1)
    written_by_library(call.operands[1], s, context, i.location);
}

bool checkert::concurrent(const accesst &x, const accesst &y) const
{
  const accesst &a = x.context <= y.context ? x : y;
  const accesst &b = x.context <= y.context ? y : x;
  if (a.context == b.context)
    return a.context != 0 && sites[a.context - 1].multi;
  if (a.context == 0)
    return a.alive.count(b.context - 1) != 0;
  return sites[a.context - 1].alive_at_create.count(b.context - 1) != 0 ||
         sites[b.context - 1].alive_at_create.count(a.context - 1) != 0;
}

void checkert::check_pair(
  const std::string &object,
  const accesst &a,
  const accesst &b)
{
  const bool common_lock =
    std::any_of(a.locks.begin(), a.locks.end(), [&](const std::string &l) {
      return !is_own_lock(l) && b.locks.count(l) != 0;
    });
  if ((a.write || b.write) && !common_lock && concurrent(a, b))
    give_up(
      "possible race on " + object + " with the access at " +
        b.where->as_string(),
      *a.where);
}

void checkert::check_pairs()
{
  std::map<std::string, std::vector<const accesst *>> by_object;
  for (const accesst &a : accesses)
    by_object[a.object].push_back(&a);
  for (const auto &[object, list] : by_object)
    for (std::size_t x = 0; x < list.size() && !unknown; x++)
      for (std::size_t y = x; y < list.size() && !unknown; y++)
        check_pair(object, *list[x], *list[y]);
}

static_race_resultt checkert::run()
{
  if (find_sites())
  {
    find_written();
    bind_pointers();
    find_releases();
    analyse(0, main_id);
    for (unsigned k = 0; k < sites.size() && !unknown; k++)
      analyse(k + 1, sites[k].start);
  }
  if (!unknown)
    check_pairs();
  if (unknown)
    return {false, *unknown};
  return {true, ""};
}

} // namespace

static_race_resultt
static_race_check(const goto_functionst &goto_functions, const namespacet &ns)
{
  return checkert(goto_functions, ns).run();
}
