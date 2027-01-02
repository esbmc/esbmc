#include <goto-programs/loop_unroll.h>
#include <util/base/prefix.h>
#include <util/expr/type_byte_size.h>
#include <algorithm>
#include <limits>
#include <optional>

bool unsound_loop_unroller::runOnLoop(loopst &loop, goto_programt &goto_program)
{
  int bound = get_loop_bounds(loop, goto_program);
  if (bound <= 0)
    return false; // Can't unroll this

  // Get loop exit goto number
  goto_programt::targett loop_exit = loop.get_original_loop_exit();
  loop_exit->make_skip();

  /* Here the Loop goto iteraction should be added if needed
   * this is only needed if this class is combined with another
   * unsound approach. Since this class is only used for bounded
   * loops we do not need to worry. */

  // If there is an inner control flow we need a map for it
  std::map<goto_programt::targett, unsigned> target_map;
  {
    size_t count = 0;
    goto_programt::targett t = loop.get_original_loop_head();
    t->make_skip();
    t++; // get first instruction of the loop
    for (; t != loop_exit; t++, count++)
    {
      assert(
        t != goto_program.instructions.end() && "Error, got invalid loop exit");
      target_map[t] = count;
    }
  }

  // we make k-1 copies, to be inserted before loop_exit

  goto_programt copies;
  for (int i = 1; i < bound; i++)
  {
    // make a copy
    std::vector<goto_programt::targett> target_vector;
    target_vector.reserve(target_map.size());
    // IF !COND GOTO X
    goto_programt::targett t = loop.get_original_loop_head();
    t++; // get first instruction of the loop
    for (; t != loop_exit; t++)
    {
      assert(t != goto_program.instructions.end());
      goto_programt::targett copied_t = copies.add_instruction(*t);
      target_vector.push_back(copied_t);
    }

    for (unsigned i = 0; i < target_vector.size(); i++)
    {
      goto_programt::targett t = target_vector[i];
      for (auto &target : t->targets)
      {
        std::map<goto_programt::targett, unsigned>::const_iterator m_it =
          target_map.find(target);
        if (m_it != target_map.end()) // intra-loop?
        {
          assert(m_it->second < target_vector.size());
          target = target_vector[m_it->second];
        }
      }
    }
  }
  // now insert copies before loop_exit
  goto_program.destructive_insert(loop_exit, copies);
  return true;
}

static bool takes_address_of(const expr2tc &e, const expr2tc &symbol)
{
  if (is_nil_expr(e))
    return false;
  if (is_address_of2t(e) && get_base_object(e) == symbol)
    return true;
  bool found = false;
  e->foreach_operand(
    [&](const expr2tc &op) { found = found || takes_address_of(op, symbol); });
  return found;
}

/// True if an instruction in [first, last) assigns symbol or a call result to
/// it.
static bool assigns(
  goto_programt::const_targett first,
  goto_programt::const_targett last,
  const expr2tc &symbol)
{
  for (; first != last; ++first)
    if (
      (first->is_assign() && to_code_assign2t(first->code).target == symbol) ||
      (first->is_function_call() &&
       to_code_function_call2t(first->code).ret == symbol))
      return true;
  return false;
}

static bool
declares(const goto_programt::instructiont &i, const expr2tc &symbol)
{
  return i.is_decl() &&
         to_code_decl2t(i.code).value == to_symbol2t(symbol).thename;
}

/// True if symbol is declared in goto_program and no instruction there takes
/// its address, so only a direct write in this function can change it.
static bool
is_unaliased_local(const expr2tc &symbol, const goto_programt &goto_program)
{
  bool declared = false;
  for (const auto &i : goto_program.instructions)
  {
    if (takes_address_of(i.code, symbol) || takes_address_of(i.guard, symbol))
      return false;
    declared |= declares(i, symbol);
  }
  return declared;
}

/// True if every run of the loop enters at its head from the instruction before
/// it and ends each iteration with the instruction before its back edge.
static bool only_back_edge_repeats(
  goto_programt::const_targett head,
  goto_programt::const_targett back_edge,
  const goto_programt &goto_program)
{
  std::unordered_set<const goto_programt::instructiont *> body;
  for (auto it = std::next(head); it != back_edge; ++it)
    body.insert(&*it);

  const auto &instructions = goto_program.instructions;
  for (auto it = instructions.begin(); it != instructions.end(); ++it)
    for (const auto &target : it->targets)
      if (
        (target == head && it != back_edge) || target == back_edge ||
        (body.contains(&*target) && !body.contains(&*it)))
        return false;
  return true;
}

/// Insert every symbol in e. Unlike get_symbols, this keeps the names that
/// contain __ESBMC_.
static void insert_symbols(
  const expr2tc &e,
  std::unordered_set<irep_idt, irep_id_hash> &symbols)
{
  if (is_nil_expr(e))
    return;
  if (is_symbol2t(e))
    symbols.insert(to_symbol2t(e).thename);
  e->foreach_operand([&](const expr2tc &op) { insert_symbols(op, symbols); });
}

/// Insert the variable that lvalue is part of, or every symbol in it if that is
/// not a single variable, as in `(c ? a : b) = 0`.
static void insert_written(
  const expr2tc &lvalue,
  std::unordered_set<irep_idt, irep_id_hash> &symbols)
{
  if (!is_nil_expr(lvalue))
    insert_symbols(get_base_object(lvalue), symbols);
}

/// Insert the variables whose address e takes and the functions it uses as a
/// value.
static void insert_escaping(
  const expr2tc &e,
  std::unordered_set<irep_idt, irep_id_hash> &symbols)
{
  if (is_nil_expr(e))
    return;
  if (is_address_of2t(e))
    insert_written(e, symbols);
  else if (is_symbol2t(e) && is_code_type(e))
    symbols.insert(to_symbol2t(e).thename);
  e->foreach_operand([&](const expr2tc &op) { insert_escaping(op, symbols); });
}

/// Record in constants the constant call passes for each parameter of callee,
/// and in unknown each parameter it passes anything else.
static void record_arguments(
  const code_function_call2t &call,
  const code_type2t &callee,
  std::unordered_map<irep_idt, BigInt, irep_id_hash> &constants,
  std::unordered_set<irep_idt, irep_id_hash> &unknown)
{
  for (std::size_t n = 0; n < callee.argument_names.size(); ++n)
  {
    const irep_idt &param = callee.argument_names[n];
    expr2tc value = n < call.operands.size() ? call.operands[n] : expr2tc();
    if (!is_nil_expr(value))
      simplify(value);
    if (
      is_nil_expr(value) || !is_constant_int2t(value) ||
      value->type != callee.arguments[n])
    {
      unknown.insert(param);
      continue;
    }
    const BigInt &c = to_constant_int2t(value).value;
    if (constants.emplace(param, c).first->second != c)
      unknown.insert(param);
  }
}

bool bounded_loop_unroller::runOnProgram(goto_functionst &goto_functions)
{
  constant_params.clear();

  // Variables that may be written or aliased, by any function since a Python
  // nonlocal is written by name, and functions that may be called indirectly.
  std::unordered_set<irep_idt, irep_id_hash> unknown;
  forall_goto_functions (f_it, goto_functions)
    for (const auto &i : f_it->second.body.instructions)
    {
      insert_escaping(i.guard, unknown);
      if (i.is_assign())
        insert_written(to_code_assign2t(i.code).target, unknown);
      if (!i.is_function_call())
      {
        insert_escaping(i.code, unknown);
        continue;
      }

      const code_function_call2t &call = to_code_function_call2t(i.code);
      insert_written(call.ret, unknown);
      insert_escaping(call.ret, unknown);
      for (const expr2tc &operand : call.operands)
        insert_escaping(operand, unknown);
      if (!is_symbol2t(call.function))
      {
        insert_escaping(call.function, unknown);
        continue;
      }
      const auto callee =
        goto_functions.function_map.find(to_symbol2t(call.function).thename);
      if (
        callee != goto_functions.function_map.end() &&
        !is_nil_type(callee->second.type))
        record_arguments(
          call, to_code_type(callee->second.type), constant_params, unknown);
    }

  forall_goto_functions (f_it, goto_functions)
    if (unknown.contains(f_it->first) && !is_nil_type(f_it->second.type))
      for (const irep_idt &param :
           to_code_type(f_it->second.type).argument_names)
        unknown.insert(param);
  std::erase_if(constant_params, [&](const auto &param) {
    return unknown.count(param.first) != 0;
  });
  return false;
}

/// The value the loop's limit has at its head: the limit itself if it is a
/// constant, its value if it is in constant_params, or c if it is a local whose
/// only assignment in the function is `limit = c` and that assignment reaches
/// the head along a path no jump can enter (#1031).
static std::optional<BigInt> loop_limit(
  const expr2tc &limit,
  goto_programt::const_targett head,
  goto_programt::const_targett back_edge,
  const goto_programt &goto_program,
  const std::unordered_map<irep_idt, BigInt, irep_id_hash> &constant_params)
{
  if (is_constant_int2t(limit))
    return to_constant_int2t(limit).value;
  if (!is_symbol2t(limit))
    return std::nullopt;
  const auto param = constant_params.find(to_symbol2t(limit).thename);
  if (param != constant_params.end())
    return param->second;
  if (!is_unaliased_local(limit, goto_program))
    return std::nullopt;

  // Walk back from the head to the nearest write of limit. No instruction in
  // between may be a jump target, so every entry into the loop passes it.
  const auto first = goto_program.instructions.begin();
  const auto last = goto_program.instructions.end();
  auto write = head;
  do
  {
    if (write == first || (write != head && write->is_target()))
      return std::nullopt;
    --write;
  } while (!assigns(write, std::next(write), limit) &&
           !declares(*write, limit));

  if (!write->is_assign())
    return std::nullopt;
  expr2tc value = to_code_assign2t(write->code).source;
  simplify(value);

  // No other assignment anywhere, and no fresh declaration inside the loop,
  // so limit keeps that value on every iteration.
  if (
    !is_constant_int2t(value) || assigns(first, write, limit) ||
    assigns(std::next(write), last, limit) ||
    std::any_of(
      head, back_edge, [&limit](const auto &i) { return declares(i, limit); }))
    return std::nullopt;
  return to_constant_int2t(value).value;
}

int bounded_loop_unroller::get_loop_bounds(
  loopst &loop,
  const goto_programt &goto_program)
{
  /**
   * This looks for the following template
   *
   * z: symbol = k0
   *
   * a: IF !(symbol < k) GOTO [...]
   * b: ... // code that only reads symbol
   * b: symbol++
   *
   * If this is matched properly then set
   * bound as k - k0 and return true
   */
  goto_programt::targett t = loop.get_original_loop_head();
  expr2tc symbol;
  BigInt k = 0;

  // 1. Check the condition. 't' should be IF !(symbol < K) THEN GOTO x
  if (!t->is_goto() || !is_not2t(t->guard))
    return -1;

  // Pattern match symbol and K, if the relation is <= then K = K + 1
  {
    auto &cond = to_not2t(t->guard).value;
    if (!is_lessthan2t(cond) && !is_lessthanequal2t(cond))
      return -1;

    const std::optional<BigInt> limit = loop_limit(
      *cond->get_sub_expr(1),
      loop.get_original_loop_head(),
      loop.get_original_loop_exit(),
      goto_program,
      constant_params);
    if (!is_symbol2t(*cond->get_sub_expr(0)) || !limit)
      return -1;

    symbol = *cond->get_sub_expr(0);
    k = *limit;
    if (is_lessthanequal2t(cond))
      k += 1;
  }

  goto_programt::targett te = loop.get_original_loop_exit();

  // Unrolling drops both jumps, so the back edge must be unconditional and the
  // condition must exit to the instruction after it.
  if (!is_true(te->guard) || t->get_target() != std::next(te))
    return -1;

  // 2. Check for symbol = symbol + 1
  te--; // the previous instruction should be the increment
  if (!te->is_assign())
    return -1;
  // for now only increments of one will work
  {
    auto &x = to_code_assign2t(te->code);
    const expr2tc one = constant_int2tc(symbol->type, 1);
    if (x.target != symbol || x.source != add2tc(symbol->type, symbol, one))
      return -1;
  }

  // 3. Look for k0
  t--; // Previous instruction from the loop creation
  BigInt k0 = 0;
  if (!t->is_assign())
    return -1;
  // Pattern matching k0 from symbol = k0
  {
    auto &x = to_code_assign2t(t->code);
    if (x.target != symbol || !is_constant_int2t(x.source))
      return -1;

    k0 = to_constant_int2t(x.source).value;
    if (k0 < 0 || k0 >= k)
      return -1;
  }

  // 4. Nothing in the loop but the increment may write symbol. Direct
  // assignments and call results show up here; writes through a pointer or
  // by a callee do not, so symbol must also be a local whose address is never
  // taken (#9975).
  t++;
  t++; // First instruction of the loop
  if (assigns(t, te, symbol) || !is_unaliased_local(symbol, goto_program))
    return -1;

  // 5. Another jump into the loop, or one past the increment, changes the
  // number of iterations (#13434).
  if (!only_back_edge_repeats(
        loop.get_original_loop_head(),
        loop.get_original_loop_exit(),
        goto_program))
    return -1;

  const BigInt bound = k - k0;
  assert(bound > 0);
  if (bound > std::numeric_limits<int>::max() || bound > BigInt(unroll_limit))
    return 0;

  number_of_bounded_loops++;
  return bound.to_int64();
}

// Recognises a call to the __ESBMC_unroll intrinsic. The symbol name is
// matched by prefix so that mangled C++ names (e.g. with a signature suffix)
// are handled the same way symex does.
static bool is_unroll_intrinsic(const goto_programt::instructiont &instruction)
{
  if (!instruction.is_function_call())
    return false;

  const expr2tc &function = to_code_function_call2t(instruction.code).function;
  return is_symbol2t(function) &&
         has_prefix(
           to_symbol2t(function).get_symbol_name(), "c:@F@__ESBMC_unroll");
}

// Instructions that may legitimately sit between an __ESBMC_unroll call and
// the head of the loop it annotates, i.e. the loop preamble. This covers
// declarations and initialisers of for-loops with several induction
// variables as well as condition side-effects of while-loops with a
// declaration in their condition (e.g. `while (int v = f())`).
//
// A loop's own setup normally shares the source line of the loop head (the
// line of the `for`/`while` keyword), so we use line equality as a heuristic
// to tell setup apart from an unrelated statement (such as a bare `f();` or
// assignment) placed between the intrinsic and the loop, which is instead
// reported as misplaced. This is line-granular: it cannot distinguish setup
// from a stray statement collapsed onto the same line, and a loop header split
// across lines is conservatively treated as misplaced. A scope-based signal
// (instructiont::scope_id) would be more robust but is only populated on the
// goto2c path, not in this preprocessing pass. Instructions without a source
// location are compiler-generated no-ops and are always skippable.
static bool is_loop_preamble(
  const goto_programt::instructiont &instruction,
  const goto_programt::instructiont &head)
{
  switch (instruction.type)
  {
  case DECL:
  case DEAD: // a C++ temporary of the initialiser ending its life
  case ASSIGN:
  case FUNCTION_CALL:
  case SKIP:
  case LOCATION:
  case OTHER:
    break;
  default:
    return false;
  }

  const irep_idt &line = instruction.location.get_line();
  if (line.empty())
    return true;

  return line == head.location.get_line() &&
         instruction.location.get_file() == head.location.get_file();
}

bool apply_intrinsic_unroller::apply_unroll(
  goto_programt::targett call,
  loopst &loop)
{
  const code_function_call2t &func_call = to_code_function_call2t(call->code);

  if (func_call.operands.size() != 1)
  {
    log_error("Invoking __ESBMC_unroll with wrong signature");
    call->dump();
    abort();
  }

  expr2tc n_unwind = func_call.operands[0];
  simplify(n_unwind);

  if (!is_constant_int2t(n_unwind))
  {
    log_error("Invoking __ESBMC_unroll with invalid (non-constant) argument");
    call->dump();
    n_unwind->dump();
    abort();
  }

  const long unwinds = to_constant_int2t(n_unwind).as_long();
  if (unwinds < 0)
  {
    log_error("Invoking __ESBMC_unroll with a negative argument");
    call->dump();
    abort();
  }

  goto_programt::targett loop_exit = loop.get_original_loop_exit();
  loop_exit->pragma_unroll_count =
    unwinds + 1; // add extra one to match pragma unroll behavior
  matched_calls.insert(&*call);
  return true;
}

bool apply_intrinsic_unroller::runOnLoop(
  loopst &loop,
  goto_programt &goto_program)
{
  // Walk backwards from the loop head across the loop preamble. The intrinsic
  // must directly precede the loop (modulo declarations/initialisers), so we
  // stop as soon as we reach an instruction that is not part of the preamble.
  // This binds the call to the nearest following loop head, which also avoids
  // accidentally annotating an enclosing loop for nested constructs such as:
  //
  //   while (1) {
  //     __ESBMC_unroll(10);
  //     for (int i = 0, j = 10; i < j; i++, j--) ;
  //   }
  goto_programt::targett head = loop.get_original_loop_head();
  for (goto_programt::targett it = head;
       it != goto_program.instructions.begin();)
  {
    --it;

    if (is_unroll_intrinsic(*it))
      return apply_unroll(it, loop);

    if (!is_loop_preamble(*it, *head))
      break;
  }

  return false;
}

// We override run() rather than a runOnFunction/runOnProgram hook because the
// misplacement warning can only be emitted once every loop has been visited
// (a misplaced call may live in a loop-free function that runOnLoop never
// reaches), and the framework offers no "after all loops" hook.
bool apply_intrinsic_unroller::run(goto_functionst &goto_functions)
{
  matched_calls.clear();

  // The base implementation visits every loop and calls runOnLoop, which
  // binds each __ESBMC_unroll call to its loop.
  goto_functions_algorithm::run(goto_functions);

  // Any __ESBMC_unroll call that was not bound to a loop is misplaced: warn
  // the user instead of silently ignoring it.
  forall_goto_functions (fit, goto_functions)
  {
    if (!fit->second.body_available)
      continue;

    forall_goto_program_instructions (iit, fit->second.body)
      if (is_unroll_intrinsic(*iit) && !matched_calls.contains(&*iit))
        log_warning(
          "__ESBMC_unroll at {} is not directly followed by a loop; the "
          "annotation will be ignored. Place it immediately before the loop "
          "it should apply to.",
          iit->location.as_string());
  }

  return true;
}
