#include "irep2/irep2_utils.h"
#include <goto-programs/goto_loops.h>
#include <util/base/prefix.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>

// True iff `expr` denotes storage reached through a pointer: a dereference,
// an index/member off pointer-reached storage, a pointer-typed symbol being
// indexed, or a conditional l-value with such a branch. A named stack array
// (array-typed symbol) returns false: a havoc can name it as a whole (#5224).
static bool indexes_through_pointer(const expr2tc &expr)
{
  if (is_dereference2t(expr))
    return true;
  if (is_if2t(expr))
    return indexes_through_pointer(to_if2t(expr).true_value) ||
           indexes_through_pointer(to_if2t(expr).false_value);
  if (is_index2t(expr))
    return indexes_through_pointer(to_index2t(expr).source_value);
  if (is_member2t(expr))
    return indexes_through_pointer(to_member2t(expr).source_value);
  // A cast base (e.g. `((unsigned char (*)[8])q)[i]`) keeps the underlying
  // pointer/array reach; look through it so the gate is not bypassed.
  if (is_typecast2t(expr))
    return indexes_through_pointer(to_typecast2t(expr).from);
  if (is_symbol2t(expr))
    return is_pointer_type(expr->type);
  return false;
}

// The pointer through which storage flagged by indexes_through_pointer is
// reached (`(*dest)[i]` -> `dest`, `p[i]` -> `p`, `p->arr[i]` -> `p`), or nil
// when no single pointer reaches it, as for a conditional l-value (#5230).
static expr2tc extract_queried_pointer(const expr2tc &expr)
{
  if (is_dereference2t(expr))
    return to_dereference2t(expr).value;
  if (is_index2t(expr))
    return extract_queried_pointer(to_index2t(expr).source_value);
  if (is_member2t(expr))
    return extract_queried_pointer(to_member2t(expr).source_value);
  if (is_typecast2t(expr))
    return extract_queried_pointer(to_typecast2t(expr).from);
  if (is_symbol2t(expr) && is_pointer_type(expr->type))
    return expr;
  return expr2tc();
}

bool check_var_name(const expr2tc &expr)
{
  if (!is_symbol2t(expr))
    return false;

  symbol2t s = to_symbol2t(expr);
  std::string identifier = s.thename.as_string();

  // fesetround writes this global, so the loop modifies it (#11195).
  if (identifier == "c:@__ESBMC_rounding_mode")
    return true;

  std::size_t found = identifier.find("__ESBMC_");
  if (found != std::string::npos)
    return false;

  found = identifier.find("return_value___");
  if (found != std::string::npos)
    return false;

  found = identifier.find("pthread_lib");
  if (found != std::string::npos)
    return false;

  // A clang USR ("c:...") also takes a '$' from a GNU identifier (`int c$`),
  // which is tracked like any other (#10111). Its '$@' encoding of a
  // class-typed parameter stays excluded: tracking those locals makes the
  // entry-condition assume of a loop that never runs vacuous
  // (regression/k-induction/cpp_stack_top_bug).
  if (has_prefix(identifier, "c:"))
  {
    for (const char *internal :
         {"::$", "$@", "$init_guard", "array_init$", "subobjects_built$"})
      if (identifier.contains(internal))
        return false;
  }
  else if (identifier.contains('$'))
    return false;

  if (identifier == "__func__")
    return false;

  if (identifier == "__PRETTY_FUNCTION__")
    return false;

  if (identifier == "__LINE__")
    return false;

  return true;
}

expr2tc havoc_object_function()
{
  return symbol2tc(
    code_type2tc(
      std::vector<type2tc>{pointer_type2tc(get_empty_type())},
      get_empty_type(),
      std::vector<irep_idt>{"ptr"},
      false),
    "c:@F@__ESBMC_havoc_object");
}

void for_each_subexpr(
  const expr2tc &e,
  const std::function<void(const expr2tc &)> &f)
{
  if (is_nil_expr(e))
    return;
  f(e);
  e->foreach_operand([&f](const expr2tc &op) { for_each_subexpr(op, f); });
}

bool allocates(const expr2tc &code, bool heap_only)
{
  bool found = false;
  for_each_subexpr(code, [&found, heap_only](const expr2tc &e) {
    if (!is_sideeffect2t(e))
      return;
    switch (to_sideeffect2t(e).kind)
    {
    case sideeffect2t::allockind::alloca:
      found |= !heap_only;
      break;
    case sideeffect2t::allockind::malloc:
    case sideeffect2t::allockind::realloc:
    case sideeffect2t::allockind::cpp_new:
    case sideeffect2t::allockind::cpp_new_arr:
      found = true;
      break;
    default:
      break;
    }
  });
  return found;
}

bool frees(const expr2tc &code)
{
  if (is_nil_expr(code))
    return false;
  if (
    is_code_free2t(code) || is_code_cpp_delete2t(code) ||
    is_code_cpp_del_array2t(code))
    return true;
  bool found = false;
  for_each_subexpr(code, [&found](const expr2tc &e) {
    found |= is_sideeffect2t(e) &&
             to_sideeffect2t(e).kind == sideeffect2t::allockind::realloc;
  });
  return found;
}

bool carries_address(const type2tc &type, bool wide_integers)
{
  if (is_pointer_type(type))
    return !is_code_type(to_pointer_type(type).subtype);
  if (is_bv_type(type))
    return wide_integers && type->get_width() >= config.ansi_c.pointer_width();
  if (is_array_type(type))
    return carries_address(to_array_type(type).subtype, wide_integers);
  if (is_struct_type(type) || is_union_type(type))
  {
    const std::vector<type2tc> members = struct_union_members(type);
    return std::any_of(
      members.begin(), members.end(), [wide_integers](const type2tc &m) {
        return carries_address(m, wide_integers);
      });
  }
  return is_symbol_type(type);
}

void reads_and_assigns(
  const goto_programt::instructiont &instr,
  std::vector<irep_idt> &reads,
  irep_idt &assigned)
{
  const auto add_reads = [&reads](const expr2tc &e) {
    for_each_subexpr(e, [&reads](const expr2tc &sub) {
      if (is_symbol2t(sub))
        reads.push_back(to_symbol2t(sub).thename);
    });
  };
  expr2tc target;
  if (instr.is_assign())
  {
    target = to_code_assign2t(instr.code).target;
    add_reads(to_code_assign2t(instr.code).source);
  }
  else if (instr.is_function_call())
  {
    const code_function_call2t &call = to_code_function_call2t(instr.code);
    target = call.ret;
    add_reads(call.function);
    for (const expr2tc &op : call.operands)
      add_reads(op);
  }
  else if (instr.is_decl())
  {
    assigned = to_code_decl2t(instr.code).value;
    add_reads(to_code_decl2t(instr.code).init);
  }
  else if (instr.type != DEAD)
    add_reads(instr.code);
  add_reads(instr.guard);

  if (!is_nil_expr(target) && is_symbol2t(target))
    assigned = to_symbol2t(target).thename;
  else
    add_reads(target);
}

std::vector<goto_programt::const_targett>
successors_of(const goto_programt &program, goto_programt::const_targett from)
{
  goto_programt::const_targetst successors;
  program.get_successors(from, successors);
  if (from->is_assert() && is_false(from->guard))
    successors.push_back(std::next(from));
  std::vector<goto_programt::const_targett> result;
  for (const goto_programt::const_targett &to : successors)
    if (to != program.instructions.end())
      result.push_back(to);
  return result;
}

std::unordered_set<const goto_programt::instructiont *> instructions_reaching(
  const goto_programt &program,
  goto_programt::const_targett head)
{
  using instructiont = goto_programt::instructiont;
  std::unordered_map<const instructiont *, std::vector<const instructiont *>>
    predecessors;
  for (auto from = program.instructions.begin();
       from != program.instructions.end();
       ++from)
    for (const goto_programt::const_targett &to : successors_of(program, from))
      predecessors[&*to].push_back(&*from);

  std::unordered_set<const instructiont *> reached{&*head};
  std::vector<const instructiont *> work{&*head};
  while (!work.empty())
  {
    const instructiont *to = work.back();
    work.pop_back();
    for (const instructiont *from : predecessors[to])
      if (reached.insert(from).second)
        work.push_back(from);
  }
  return reached;
}

/// Tarjan's strongly connected components of \p program, numbered per
/// instruction: two instructions share a number when each reaches the other.
static std::unordered_map<const goto_programt::instructiont *, size_t>
cycle_components(const goto_programt &program)
{
  using instructiont = goto_programt::instructiont;
  struct framet
  {
    const instructiont *node;
    std::vector<goto_programt::const_targett> next;
    size_t visited = 0;
  };
  std::unordered_map<const instructiont *, size_t> index;
  std::unordered_map<const instructiont *, size_t> low;
  std::unordered_map<const instructiont *, size_t> component;
  std::unordered_set<const instructiont *> on_stack;
  std::vector<const instructiont *> stack;
  std::vector<framet> frames;
  size_t counter = 0;
  size_t components = 0;

  auto enter = [&](goto_programt::const_targett it) {
    index[&*it] = low[&*it] = counter++;
    stack.push_back(&*it);
    on_stack.insert(&*it);
    frames.push_back({&*it, successors_of(program, it)});
  };

  for (auto root = program.instructions.begin();
       root != program.instructions.end();
       ++root)
  {
    if (index.contains(&*root))
      continue;
    enter(root);
    while (!frames.empty())
    {
      framet &top = frames.back();
      if (top.visited < top.next.size())
      {
        const goto_programt::const_targett to = top.next[top.visited++];
        if (!index.contains(&*to))
          enter(to);
        else if (on_stack.contains(&*to))
          low[top.node] = std::min(low[top.node], index[&*to]);
        continue;
      }
      const instructiont *node = top.node;
      frames.pop_back();
      if (!frames.empty())
        low[frames.back().node] = std::min(low[frames.back().node], low[node]);
      if (low[node] != index[node])
        continue;
      const instructiont *member;
      do
      {
        member = stack.back();
        stack.pop_back();
        on_stack.erase(member);
        component[member] = components;
      } while (member != node);
      ++components;
    }
  }
  return component;
}

std::unordered_set<const goto_programt::instructiont *> loop_members(
  const goto_programt &program,
  goto_programt::const_targett head,
  goto_programt::const_targett latch)
{
  using instructiont = goto_programt::instructiont;
  // Forward from the head, never through it again, noting each edge taken.
  std::unordered_set<const instructiont *> reached{&*head};
  std::unordered_map<const instructiont *, std::vector<const instructiont *>>
    predecessors;
  std::vector<goto_programt::const_targett> work{head};
  while (!work.empty())
  {
    const goto_programt::const_targett from = work.back();
    work.pop_back();
    for (const goto_programt::const_targett &to : successors_of(program, from))
    {
      predecessors[&*to].push_back(&*from);
      if (reached.insert(&*to).second)
        work.push_back(to);
    }
  }

  // Back from every back edge to the head along those edges, stopping at the
  // head: two back edges to one head make one loop. A loop around this one
  // also re-enters the head, but not by a backward jump to it.
  std::vector<const instructiont *> back{&*latch};
  for (const instructiont *from : predecessors[&*head])
    if (from->is_backwards_goto() && from->targets.front() == head)
      back.push_back(from);
  std::unordered_set<const instructiont *> members(back.begin(), back.end());
  members.insert(&*head);
  while (!back.empty())
  {
    const instructiont *to = back.back();
    back.pop_back();
    for (const instructiont *from : predecessors[to])
      if (members.insert(from).second)
        back.push_back(from);
  }
  return members;
}

void goto_loopst::find_function_loops()
{
  for (goto_programt::instructionst::iterator it =
         goto_function.body.instructions.begin();
       it != goto_function.body.instructions.end();
       ++it)
  {
    // We found a loop, let's record its instructions
    if (it->is_backwards_goto())
    {
      assert(it->targets.size() == 1);
      goto_programt::instructionst::iterator &loop_head = *it->targets.begin();
      goto_programt::instructionst::iterator &loop_exit = it;

      // This means something like:
      // A: if(g) goto A;
      // Convert it into: assume(!g);
      // Identity is the list node, not the location number: numbers go stale
      // whenever a pass inserts instructions, and two distinct instructions
      // sharing one would rewrite a real branch into assume(!g).
      if (loop_head == loop_exit)
      {
        // For `A: goto A;` (unconditional self-loop) this rewrite produces
        // assume(false), which erases an infinite empty loop. That is fine for
        // reachability, but under --termination it masks the very
        // non-termination the property checks (the loop never exits, so the
        // program does not terminate). Leave the self-loop in place so the
        // termination analysis / forward condition can observe it. Mirrors the
        // identical guard in goto_loop_simplify.cpp. See issue #4426.
        if (!config.options.get_bool_option("termination"))
        {
          simplify(loop_head->guard);
          it->make_assumption(not2tc(loop_head->guard));
        }
        continue;
      }
      create_function_loop(loop_head, loop_exit);
    }
  }
}

void goto_loopst::create_function_loop(
  goto_programt::instructionst::iterator loop_head,
  goto_programt::instructionst::iterator loop_exit)
{
  function_loops.emplace_front();
  function_loopst::iterator it1 = function_loops.begin();

  // Set original iterators
  it1->set_original_loop_head(loop_head);
  it1->set_original_loop_exit(loop_exit);

  // Push the current function name to the list of functions
  std::vector<irep_idt> function_names;
  function_names.push_back(function_name);

  if (writes == loop_walkt::members)
  {
    const auto members = loop_members(goto_function.body, loop_head, loop_exit);
    for (auto i = goto_function.body.instructions.begin();
         i != goto_function.body.instructions.end();
         ++i)
      if (members.contains(&*i))
        get_modified_variables(i, it1, function_names);
  }
  else if (writes == loop_walkt::cycling)
  {
    if (!components)
      components = cycle_components(goto_function.body);
    const size_t head_component = components->at(&*loop_head);
    for (auto i = loop_head; i != loop_exit; ++i)
      if (components->at(&*i) == head_component)
        get_modified_variables(i, it1, function_names);
  }
  else
    for (auto i = loop_head; i != loop_exit; ++i)
      get_modified_variables(i, it1, function_names);

  // Include loop_exit
  it1->set_size(std::distance(loop_head, loop_exit) + 1);
}

/// True when a write target is storage reached through a pointer (`*p = ...`,
/// `p->f = ...`, `p->e[i] = ...`, `((S *)v)->f = ...`): nothing named is
/// written, so a havoc over named symbols cannot cover it. Writing the pointer
/// variable itself (`p = ...`) names a symbol the havoc does cover.
static bool writes_through_pointer(const expr2tc &lhs)
{
  return !is_nil_expr(lhs) && !is_symbol2t(lhs) && indexes_through_pointer(lhs);
}

// `*p` when `lhs` writes inside it: `*p` or a member chain `p->f.g`. An
// element write (`p->a[i]`) can leave the declared type through a flexible
// array member, so it is resolved through the pointer instead.
static expr2tc written_pointee(const expr2tc &lhs)
{
  if (is_member2t(lhs))
    return written_pointee(to_member2t(lhs).source_value);
  // Symex cannot assign a whole array through a dereference.
  if (
    is_dereference2t(lhs) && is_symbol2t(to_dereference2t(lhs).value) &&
    !is_array_type(lhs->type))
    return lhs;
  return expr2tc();
}

static void record_pointer_write(loopst &loop, const expr2tc &lhs)
{
  loop.set_writes_through_pointer();
  const expr2tc pointee = written_pointee(lhs);
  const expr2tc ptr = extract_queried_pointer(lhs);
  if (!is_nil_expr(pointee))
    loop.add_written_pointee(pointee);
  else if (!is_nil_expr(ptr))
    loop.add_written_pointer(ptr);
  else
    loop.set_unnamed_pointer_write();
}

// Bodyless intrinsics that symex runs, and the arguments they write through:
// the memory intrinsics their first, the scanf family each one past the format.
static std::vector<expr2tc>
written_arguments(const irep_idt &function, const std::vector<expr2tc> &args)
{
  static const std::unordered_map<std::string, size_t> first_written{
    {"c:@F@__ESBMC_memcpy", 0},
    {"c:@F@__ESBMC_memmove", 0},
    {"c:@F@__ESBMC_memset", 0},
    {"c:@F@__ESBMC_init_object", 0},
    {"c:@F@__ESBMC_havoc_object_unchecked", 0},
    {"c:@F@__ESBMC_havoc_target", 0},
    {"c:@F@scanf", 1},
    {"c:@F@sscanf", 2},
    {"c:@F@fscanf", 2}};
  const auto it = first_written.find(function.as_string());
  if (it == first_written.end())
    return {};
  if (it->second == 0)
    return {args.begin(), args.begin() + std::min<size_t>(args.size(), 1)};
  std::vector<expr2tc> written;
  for (size_t i = it->second; i < args.size(); i++)
    if (is_pointer_type(args[i]->type))
      written.push_back(args[i]);
  return written;
}

void goto_loopst::function_summaryt::record_write(const expr2tc &lhs)
{
  const expr2tc ptr = extract_queried_pointer(lhs);
  if (is_nil_expr(ptr))
    unnamed_write = true;
  else
    written_pointers.insert(ptr);
}

static expr2tc replace_symbols(
  const expr2tc &e,
  const std::unordered_map<irep_idt, expr2tc, irep_id_hash> &by)
{
  if (is_nil_expr(e))
    return e;
  if (is_symbol2t(e))
  {
    auto it = by.find(to_symbol2t(e).thename);
    if (it == by.end())
      return e;
    if (it->second->type == e->type)
      return it->second;
    return typecast2tc(e->type, it->second);
  }
  // Rewrite each operand once: a second pass to build the copy would make the
  // walk exponential in the expression's depth (#13243).
  std::vector<expr2tc> ops;
  bool changed = false;
  e->foreach_operand([&by, &ops, &changed](const expr2tc &op) {
    ops.push_back(replace_symbols(op, by));
    changed = changed || ops.back() != op;
  });
  if (!changed)
    return e;
  expr2tc copy = e;
  size_t i = 0;
  copy->Foreach_operand([&ops, &i](expr2tc &op) { op = ops[i++]; });
  return copy;
}

/// Restate the callee's written pointers in the caller's scope: a parameter
/// the callee never reassigns holds the argument this call passes, which
/// resolves more precisely than the parameter every call site shares.
void goto_loopst::function_summaryt::bind_arguments(
  const goto_functiont &callee,
  const std::vector<expr2tc> &arguments)
{
  if (!is_code_type(callee.type))
    return;
  const code_type2t &type = to_code_type(callee.type);
  std::unordered_set<irep_idt, irep_id_hash> reassigned = address_taken;
  for (const expr2tc &v : modified)
    if (is_symbol2t(v))
      reassigned.insert(to_symbol2t(v).thename);

  // check_var_name filters the modified set, and an assignment through the
  // parameter's own address never enters it, so both are ruled out here.
  std::unordered_map<irep_idt, expr2tc, irep_id_hash> actual;
  const std::size_t n = std::min(
    {type.arguments.size(), type.argument_names.size(), arguments.size()});
  for (std::size_t i = 0; i < n; ++i)
    if (
      !is_nil_expr(arguments[i]) && !type.argument_names[i].empty() &&
      !reassigned.contains(type.argument_names[i]) &&
      check_var_name(symbol2tc(type.arguments[i], type.argument_names[i])))
      actual.emplace(type.argument_names[i], arguments[i]);
  if (actual.empty())
    return;

  loopst::loop_varst bound;
  for (const expr2tc &ptr : written_pointers)
    bound.insert(replace_symbols(ptr, actual));
  written_pointers = std::move(bound);
}

using local_namest = std::unordered_set<irep_idt, irep_id_hash>;

std::unordered_set<irep_idt, irep_id_hash>
local_names(const goto_functiont &callee)
{
  local_namest locals;
  if (is_code_type(callee.type))
    for (const irep_idt &name : to_code_type(callee.type).argument_names)
      locals.insert(name);
  for (const auto &instr : callee.body.instructions)
    if (instr.is_decl())
      locals.insert(to_code_decl2t(instr.code).value);
  return locals;
}

// The callee's own variable that a write through its address, `*(T *)&tmp`,
// changes: storage that dies when the call returns. Nil for any other write.
static expr2tc
written_callee_local(const expr2tc &target, const local_namest &locals)
{
  if (!is_dereference2t(target))
    return expr2tc();
  expr2tc ptr = to_dereference2t(target).value;
  while (is_typecast2t(ptr))
    ptr = to_typecast2t(ptr).from;
  if (!is_address_of2t(ptr))
    return expr2tc();
  const expr2tc obj = whole_object(to_address_of2t(ptr).ptr_obj);
  return is_symbol2t(obj) && locals.contains(to_symbol2t(obj).thename)
           ? obj
           : expr2tc();
}

void goto_loopst::function_summaryt::drop_callee_locals(
  const goto_functiont &callee)
{
  const local_namest locals = local_names(callee);

  for (loopst::loop_varst *vars : {&modified, &unmodified})
    for (auto it = vars->begin(); it != vars->end();)
      it = is_symbol2t(*it) && locals.contains(to_symbol2t(*it).thename)
             ? vars->erase(it)
             : std::next(it);
}

void goto_loopst::collect_loop_symbols(
  const expr2tc &expr,
  loopst::loop_varst &out) const
{
  if (is_nil_expr(expr))
    return;

  expr->foreach_operand(
    [this, &out](const expr2tc &e) { collect_loop_symbols(e, out); });

  if (is_symbol2t(expr) && check_var_name(expr))
    out.insert(expr);
}

// `p->a[i]` with `a` a fixed-size array member: the element lies inside `*p`,
// which a havoc through the pointer covers whole. A flexible array member can
// reach past `*p`, so it does not qualify (#11491).
static bool element_inside_pointee(const expr2tc &array)
{
  if (!is_member2t(array) || !is_array_type(array->type))
    return false;
  const array_type2t &type = to_array_type(array->type);
  return !type.size_is_infinite && !is_nil_expr(type.array_size) &&
         is_constant_int2t(type.array_size) &&
         !to_constant_int2t(type.array_size).value.is_zero();
}

// Walk an assignment LHS, classifying each leaf symbol as modified or
// merely read. See add_loop_var for the rationale; this is the same
// distinction applied to the function-summary path.
void goto_loopst::collect_lhs_symbols(
  const expr2tc &expr,
  function_summaryt &out) const
{
  if (is_nil_expr(expr))
    return;

  if (is_dereference2t(expr))
  {
    collect_loop_symbols(to_dereference2t(expr).value, out.unmodified);
    return;
  }
  if (is_index2t(expr))
  {
    const index2t &idx = to_index2t(expr);
    // An array-element write into pointer-reached memory cannot be havoc'd
    // by the inductive step, making its hypothesis unsound (#5224).
    if (
      indexes_through_pointer(idx.source_value) &&
      !element_inside_pointee(idx.source_value))
      out.modifies_pointer_array = true;
    collect_lhs_symbols(idx.source_value, out);
    collect_loop_symbols(idx.index, out.unmodified);
    return;
  }

  expr->foreach_operand(
    [this, &out](const expr2tc &e) { collect_lhs_symbols(e, out); });

  if (is_symbol2t(expr) && check_var_name(expr))
    out.modified.insert(expr);
}

void goto_loopst::merge_summary(
  const function_summaryt &from,
  function_summaryt &out)
{
  out.modified.insert(from.modified.begin(), from.modified.end());
  out.unmodified.insert(from.unmodified.begin(), from.unmodified.end());
  out.modifies_pointer_array |= from.modifies_pointer_array;
  out.writes_through_pointer |= from.writes_through_pointer;
  out.pointer_write_unresolvable |= from.pointer_write_unresolvable;
  out.written_pointers.insert(
    from.written_pointers.begin(), from.written_pointers.end());
  out.unnamed_write |= from.unnamed_write;
  out.pointer_stores.named |= from.pointer_stores.named;
  out.pointer_stores.reached |= from.pointer_stores.reached;
  out.address_taken.insert(
    from.address_taken.begin(), from.address_taken.end());
}

/// What a function assigns to each variable: nil for a value it does not name,
/// such as the result of a call, and for a write to part of the variable.
using definitionst =
  std::unordered_map<irep_idt, std::vector<expr2tc>, irep_id_hash>;

static void
define(definitionst &definitions, const expr2tc &target, const expr2tc &value)
{
  if (is_nil_expr(target))
    return;
  const expr2tc object = whole_object(target);
  if (is_symbol2t(object))
    definitions[to_symbol2t(object).thename].push_back(
      object == target ? value : expr2tc());
}

/// The pointer that \p ptr is cast or offset from.
static expr2tc base_pointer(expr2tc ptr)
{
  while (!is_nil_expr(ptr))
  {
    if (is_typecast2t(ptr))
      ptr = to_typecast2t(ptr).from;
    else if (is_add2t(ptr) && is_pointer_type(to_add2t(ptr).side_1->type))
      ptr = to_add2t(ptr).side_1;
    else if (is_add2t(ptr) && is_pointer_type(to_add2t(ptr).side_2->type))
      ptr = to_add2t(ptr).side_2;
    else if (is_sub2t(ptr) && is_pointer_type(to_sub2t(ptr).side_1->type))
      ptr = to_sub2t(ptr).side_1;
    else if (is_address_of2t(ptr))
    {
      const expr2tc object = whole_object(to_address_of2t(ptr).ptr_obj);
      if (!is_dereference2t(object))
        break;
      ptr = to_dereference2t(object).value;
    }
    else
      break;
  }
  return ptr;
}

/// The pointer a sprintf call stores its output through, nil when \p instr
/// makes no such call. Symex runs the call, which is an expression.
static expr2tc printed_through(const goto_programt::instructiont &instr)
{
  const expr2tc &code =
    instr.is_assign() ? to_code_assign2t(instr.code).source : instr.code;
  if (is_nil_expr(code) || !is_code_printf2t(code))
    return expr2tc();
  const code_printf2t &call = to_code_printf2t(code);
  switch (call.kind)
  {
  case printf_kindt::PRINTF:
  case printf_kindt::FPRINTF:
  case printf_kindt::DPRINTF:
  case printf_kindt::VPRINTF:
  case printf_kindt::VFPRINTF:
    return expr2tc();
  case printf_kindt::SPRINTF:
  case printf_kindt::SNPRINTF:
  case printf_kindt::VSPRINTF:
  case printf_kindt::VSNPRINTF:
  case printf_kindt::ASPRINTF:
  case printf_kindt::VASPRINTF:
    return call.operands.front();
  }
  return expr2tc();
}

/// The variable \p ptr points into, which a havoc can name. Nil when it may
/// hold an address: the analyses of a pointer's targets follow assignments, so
/// they miss the one asprintf makes.
static expr2tc printed_variable(const expr2tc &ptr)
{
  const expr2tc base = base_pointer(ptr);
  if (!is_address_of2t(base))
    return expr2tc();
  const expr2tc object = whole_object(to_address_of2t(base).ptr_obj);
  return check_var_name(object) && !carries_address(object->type, false)
           ? object
           : expr2tc();
}

/// The caller havocs what a call's pointer arguments point to, which covers a
/// write through a pointer parameter, or through a local that only ever holds
/// one (#13877), and nothing else: not a global pointer, nor a pointer loaded
/// through the parameter. The havoc covers the whole object, so an offset from
/// the parameter (`p[1]`) is covered too.
static bool holds_argument(
  const expr2tc &ptr,
  const std::vector<irep_idt> &params,
  const local_namest &locals,
  const definitionst &definitions,
  local_namest &visited)
{
  const expr2tc base = base_pointer(ptr);
  if (is_nil_expr(base) || !is_symbol2t(base))
    return false;
  const irep_idt &name = to_symbol2t(base).thename;
  if (!visited.insert(name).second)
    return true;

  const auto assigned = definitions.find(name);
  // The caller only havocs through the arguments that have a pointer type.
  const bool holds = std::count(params.begin(), params.end(), name)
                       ? is_pointer_type(base->type)
                       : locals.contains(name) && assigned != definitions.end();
  return holds && (assigned == definitions.end() ||
                   std::all_of(
                     assigned->second.begin(),
                     assigned->second.end(),
                     [&](const expr2tc &value) {
                       return holds_argument(
                         value, params, locals, definitions, visited);
                     }));
}

/// Whether \p ptr is, or is cast from, a pointer to storage that can hold a
/// data address.
static bool casts_address_holder(const expr2tc &ptr)
{
  for (expr2tc e = ptr; is_typecast2t(e); e = to_typecast2t(e).from)
  {
    const type2tc &from = to_typecast2t(e).from->type;
    if (
      is_pointer_type(from) &&
      carries_address(to_pointer_type(from).subtype, false))
      return true;
  }
  return false;
}

/// Whether a store to \p target may change a pointer kept in memory: its type
/// can hold an address, or it overlaps storage that can, a member of a union
/// with a pointer member or a write through a cast of a pointer to a pointer.
/// Such a store of an integer changes the pointer too (#13354).
static bool may_store_address(const expr2tc &target)
{
  if (carries_address(target->type, false))
    return true;
  for (expr2tc e = target;;)
  {
    if (is_member2t(e))
    {
      e = to_member2t(e).source_value;
      if (is_union_type(e->type) && carries_address(e->type, false))
        return true;
    }
    else if (is_index2t(e))
      e = to_index2t(e).source_value;
    else
      return is_dereference2t(e) &&
             casts_address_holder(to_dereference2t(e).value);
  }
}

void pointer_storest::add(
  const expr2tc &target,
  const std::unordered_set<irep_idt, irep_id_hash> &unaliased)
{
  if (is_nil_expr(target) || !may_store_address(target))
    return;
  const expr2tc object = whole_object(target);
  if (!is_symbol2t(object))
    reached = true;
  else if (!unaliased.contains(to_symbol2t(object).thename))
    named = true;
}

void goto_loopst::note_pointer_write(
  const expr2tc &target,
  function_summaryt &local,
  std::vector<expr2tc> &written_ptrs)
{
  if (!writes_through_pointer(target))
    return;
  local.writes_through_pointer = true;
  local.record_write(target);
  written_ptrs.push_back(extract_queried_pointer(target));
}

void goto_loopst::note_intrinsic_write(
  const expr2tc &ptr,
  function_summaryt &local,
  std::vector<expr2tc> &written_ptrs)
{
  local.writes_through_pointer = true;
  local.modifies_pointer_array = true;
  local.written_pointers.insert(ptr);
  written_ptrs.push_back(ptr);
}

void goto_loopst::note_printed_write(
  const goto_programt::instructiont &instr,
  const std::unordered_set<irep_idt, irep_id_hash> &locals,
  function_summaryt &local,
  std::vector<expr2tc> &written_ptrs)
{
  const expr2tc ptr = printed_through(instr);
  if (is_nil_expr(ptr))
    return;
  const expr2tc variable = printed_variable(ptr);
  if (is_nil_expr(variable))
    note_intrinsic_write(ptr, local, written_ptrs);
  else if (!locals.contains(to_symbol2t(variable).thename))
  {
    local.writes_through_pointer = true;
    local.modified.insert(variable);
  }
}

/// The calls --loop-write-check puts around a loop's abstract iteration: symex
/// reads them, they have no body and write nothing.
static bool is_loop_region_marker(const irep_idt &name)
{
  return name == "c:@F@__ESBMC_loop_region_begin" ||
         name == "c:@F@__ESBMC_loop_region_end";
}

bool goto_loopst::summarise_call(
  const code_function_call2t &call,
  std::vector<irep_idt> &in_progress,
  function_summaryt &local,
  std::vector<expr2tc> &written_ptrs,
  const std::unordered_set<irep_idt, irep_id_hash> &locals)
{
  note_pointer_write(call.ret, local, written_ptrs);
  local.pointer_stores.add(call.ret, locals);
  collect_loop_symbols(call.ret, local.modified);

  if (is_dereference2t(call.function))
  {
    local.writes_through_pointer = true;
    local.pointer_write_unresolvable = true;
    return true;
  }

  const irep_idt &callee = to_symbol2t(call.function).thename;
  if (is_loop_region_marker(callee))
    return true;
  for (const expr2tc &arg : written_arguments(callee, call.operands))
    note_intrinsic_write(arg, local, written_ptrs);
  // Cycle cut: matches the legacy "do nothing on recursion" behaviour. The
  // result is incomplete so it is not cached — the missing recursive
  // contributions are call-site dependent.
  if (
    std::find(in_progress.begin(), in_progress.end(), callee) !=
    in_progress.end())
    return false;

  function_summaryt callee_summary;
  const bool complete =
    compute_function_summary(callee, in_progress, callee_summary);
  if (callee_summary.writes_through_pointer)
    for (const expr2tc &arg : call.operands)
      if (!is_nil_expr(arg) && is_pointer_type(arg->type))
        written_ptrs.push_back(arg);
  callee_summary.bind_arguments(
    goto_functions.function_map.at(callee), call.operands);
  callee_summary.drop_callee_locals(goto_functions.function_map.at(callee));
  merge_summary(callee_summary, local);
  return complete;
}

bool goto_loopst::compute_function_summary(
  const irep_idt &fname,
  std::vector<irep_idt> &in_progress,
  function_summaryt &out)
{
  auto cached = function_summary_cache.find(fname);
  if (cached != function_summary_cache.end())
  {
    merge_summary(cached->second, out);
    return true;
  }

  auto it = goto_functions.function_map.find(fname);
  if (it == goto_functions.function_map.end())
  {
    log_error("failed to find `{}' in function_map", id2string(fname));
    abort();
  }
  if (!it->second.body_available)
  {
    // Under this option symex lets the call write globals and what pointers
    // reach (#12005); an ESBMC intrinsic has its own model. vsscanf writes
    // through arguments that only symex can name.
    function_summaryt &summary = function_summary_cache[fname];
    summary.writes_through_pointer = summary.pointer_write_unresolvable =
      summary.unnamed_write =
        (config.options.get_bool_option("havoc-undefined-functions") &&
         !has_prefix(id2string(fname), "c:@F@__ESBMC_")) ||
        !input_without_va_list(fname).empty();
    merge_summary(summary, out);
    return true;
  }

  in_progress.push_back(fname);
  bool complete = true;
  function_summaryt local;
  std::vector<expr2tc> written_ptrs;
  definitionst definitions;
  const local_namest locals = local_names(it->second);

  for (const auto &instr : it->second.body.instructions)
  {
    // A variable whose address the callee takes can be reassigned through
    // that address, which collect_lhs_symbols does not see.
    get_address_taken(instr.code, local.address_taken);
    get_address_taken(instr.guard, local.address_taken);
    note_printed_write(instr, locals, local, written_ptrs);
    if (instr.is_assign())
    {
      const expr2tc &target = to_code_assign2t(instr.code).target;
      if (const expr2tc object = written_callee_local(target, locals))
        define(definitions, object, expr2tc());
      else
        note_pointer_write(target, local, written_ptrs);
      define(definitions, target, to_code_assign2t(instr.code).source);
      local.pointer_stores.add(target, locals);
      collect_lhs_symbols(target, local);
    }
    else if (instr.is_function_call())
    {
      define(definitions, to_code_function_call2t(instr.code).ret, expr2tc());
      if (!summarise_call(
            to_code_function_call2t(instr.code),
            in_progress,
            local,
            written_ptrs,
            locals))
        complete = false;
    }
    else if (instr.is_goto() || instr.is_assert() || instr.is_assume())
    {
      collect_loop_symbols(instr.guard, local.unmodified);
    }
  }

  in_progress.pop_back();

  const std::vector<irep_idt> &params =
    to_code_type(it->second.type).argument_names;
  local.pointer_write_unresolvable |= !std::all_of(
    written_ptrs.begin(), written_ptrs.end(), [&](const expr2tc &ptr) {
      local_namest visited;
      return holds_argument(ptr, params, locals, definitions, visited);
    });

  // Fold local into out regardless of completeness.
  merge_summary(local, out);

  if (complete)
    function_summary_cache[fname] = std::move(local);
  return complete;
}

/// A callee writing through its own parameter names storage the caller cannot:
/// the parameter is out of scope at the call. The call's own pointer arguments
/// are what it was handed, so record those and let the havoc reach the pointee
/// through them. Recording an argument the callee never writes only widens the
/// abstraction, which stays sound (issue #7478).
static void
record_callee_pointer_writes(loopst &loop, const code_function_call2t &call)
{
  loop.set_writes_through_pointer();

  for (const expr2tc &arg : call.operands)
    if (!is_nil_expr(arg) && is_pointer_type(arg->type))
      loop.add_pointer_array_write_ptr(arg);
}

void goto_loopst::apply_callee_summary(
  loopst &loop,
  const function_summaryt &summary,
  const code_function_call2t &call)
{
  for (const auto &v : summary.modified)
    loop.add_modified_var_to_loop(v);
  for (const auto &v : summary.unmodified)
    loop.add_unmodified_var_to_loop(v);
  if (summary.writes_through_pointer)
    record_callee_pointer_writes(loop, call);
  if (summary.pointer_write_unresolvable)
    loop.set_pointer_array_write_unresolvable();
  for (const auto &ptr : summary.written_pointers)
    loop.add_written_pointer(ptr);
  if (summary.unnamed_write)
    loop.set_unnamed_pointer_write();
  // Havocking through the call's arguments cannot cover an element the
  // callee writes past them (#5230).
  if (summary.modifies_pointer_array)
    loop.set_pointer_array_write_unresolvable();
}

static void record_intrinsic_write(loopst &loop, const expr2tc &ptr)
{
  loop.set_writes_through_pointer();
  loop.set_pointer_array_write_unresolvable();
  loop.add_written_pointer(ptr);
}

/// Flagged as a pointer write even when a variable is named, for the passes
/// that only look for assignments to variables (goto_recurrent_state).
static void
record_printed_write(loopst &loop, const goto_programt::instructiont &instr)
{
  const expr2tc ptr = printed_through(instr);
  if (is_nil_expr(ptr))
    return;
  if (const expr2tc variable = printed_variable(ptr))
  {
    loop.set_writes_through_pointer();
    loop.add_modified_var_to_loop(variable);
  }
  else
    record_intrinsic_write(loop, ptr);
}

void goto_loopst::get_modified_variables(
  goto_programt::instructionst::iterator instruction,
  function_loopst::iterator loop,
  std::vector<irep_idt> &function_names)
{
  record_printed_write(*loop, *instruction);

  if (instruction->is_assign())
  {
    const code_assign2t &assign = to_code_assign2t(instruction->code);
    if (writes_through_pointer(assign.target))
      record_pointer_write(*loop, assign.target);
    add_loop_var(*loop, assign.target, true);
  }
  else if (instruction->is_function_call())
  {
    code_function_call2t &function_call =
      to_code_function_call2t(instruction->code);

    // First, add its return
    if (writes_through_pointer(function_call.ret))
      record_pointer_write(*loop, function_call.ret);
    add_loop_var(*loop, function_call.ret, true);

    // A call through a function pointer hides the callee's writes from the
    // summary, so a pointer write inside it would leave the loop looking
    // havoc-covered when it is not (issue #7478).
    if (is_dereference2t(function_call.function))
    {
      loop->set_writes_through_pointer();
      loop->set_pointer_array_write_unresolvable();
      loop->add_indirect_callee(to_dereference2t(function_call.function).value);
      return;
    }

    const irep_idt &identifier = to_symbol2t(function_call.function).thename;
    if (is_loop_region_marker(identifier))
      return;
    for (const expr2tc &arg :
         written_arguments(identifier, function_call.operands))
      record_intrinsic_write(*loop, arg);

    // This means recursion, do nothing — matches legacy behaviour.
    if (
      std::find(function_names.begin(), function_names.end(), identifier) !=
      function_names.end())
      return;

    // Compute (or fetch the cached) summary of the callee. Two loops that
    // both call the same helper now share the helper's per-symbol set
    // instead of re-walking the helper from scratch.
    function_summaryt summary;
    compute_function_summary(identifier, function_names, summary);
    summary.bind_arguments(
      goto_functions.function_map.at(identifier), function_call.operands);
    summary.drop_callee_locals(goto_functions.function_map.at(identifier));
    apply_callee_summary(*loop, summary, function_call);
  }
  else if (
    instruction->is_goto() || instruction->is_assert() ||
    instruction->is_assume())
  {
    add_loop_var(*loop, instruction->guard, false);
  }
}

static void record_pointer_array_write(loopst &loop, const expr2tc &ptr)
{
  if (is_nil_expr(ptr))
    loop.set_pointer_array_write_unresolvable();
  else
    loop.add_pointer_array_write_ptr(ptr);
}

// Walk \p expr to its root symbol, keeping the member chain nearest to it:
// that is what a havoc must cover, whatever the indices further out select.
static bool split_member_write(
  const expr2tc &expr,
  expr2tc &root,
  expr2tc &chain,
  std::vector<expr2tc> &indices)
{
  root = expr;
  while (!is_symbol2t(root))
  {
    if (is_member2t(root))
    {
      // Union members overlap, so havocing one leaves its aliases stale.
      if (is_union_type(to_member2t(root).source_value->type))
        return false;
      chain = root;
      root = to_member2t(root).source_value;
    }
    else if (is_index2t(root))
    {
      indices.push_back(to_index2t(root).index);
      chain = expr2tc();
      root = to_index2t(root).source_value;
    }
    else
      return false;
  }
  return !is_nil_expr(chain);
}

void goto_loopst::add_loop_var(
  loopst &loop,
  const expr2tc &expr,
  bool is_modified)
{
  if (is_nil_expr(expr))
    return;

  // When walking an assign LHS, only the storage being written counts as
  // modified; sub-expressions used to *locate* that storage are reads.
  //   `*p = ...`        — pointer `p` is read, the pointee is modified
  //   `arr[i] = ...`    — index `i` is read, `arr` element is modified
  //   `s.f = ...`       — member `s.f` is modified, not all of `s`
  // Without this distinction `*Var_Ptr = ...` adds `Var_Ptr` to the loop's
  // modified set, which then causes the inductive step to havoc the
  // pointer at loop entry — unsound if the loop never reassigns it.
  if (is_modified)
  {
    expr2tc root;
    expr2tc chain;
    std::vector<expr2tc> indices;
    if (split_member_write(expr, root, chain, indices) && check_var_name(root))
    {
      loop.add_modified_member_to_loop(root, chain);
      for (const expr2tc &i : indices)
        add_loop_var(loop, i, false);
      return;
    }
  }
  if (is_modified && is_dereference2t(expr))
  {
    // The pointee has no named symbol, so record the pointer for the
    // loop-invariant schema to havoc through; an unextractable pointer leaves
    // the write uncoverable and the schema declines (#5230, #7478).
    record_pointer_array_write(loop, extract_queried_pointer(expr));
    add_loop_var(loop, to_dereference2t(expr).value, false);
    return;
  }
  if (is_modified && is_index2t(expr))
  {
    const index2t &idx = to_index2t(expr);
    // An array-element write into pointer-reached memory (e.g. `p[i]`,
    // `(*p)[i]`) has no named symbol to havoc (#5224); a stack array
    // (array-typed symbol source) is havoc'd as a whole symbol.
    if (indexes_through_pointer(idx.source_value))
      record_pointer_array_write(
        loop, extract_queried_pointer(idx.source_value));
    add_loop_var(loop, idx.source_value, true);
    add_loop_var(loop, idx.index, false);
    return;
  }

  expr->foreach_operand([this, &loop, &is_modified](const expr2tc &e) {
    add_loop_var(loop, e, is_modified);
  });

  if (is_symbol2t(expr) && check_var_name(expr))
  {
    if (is_modified)
      loop.add_modified_var_to_loop(expr);
    else
      loop.add_unmodified_var_to_loop(expr);
  }
}

void goto_loopst::dump() const
{
  for (const auto &function_loop : function_loops)
    function_loop.dump();
}