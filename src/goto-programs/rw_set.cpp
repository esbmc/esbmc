#include <goto-programs/rw_set.h>
#include <pointer-analysis/goto_program_dereference.h>
#include <util/arith/arith_tools.h>
#include <util/base/filesystem.h>
#include <util/expr/expr_util.h>
#include <util/expr/type_byte_size.h>
#include <util/symtab/namespace.h>
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>
#include <algorithm>
#include <unordered_set>

static bool is_untracked_global(const irep_idt &name)
{
  static const std::unordered_set<std::string> names = {
    "__ESBMC_alloc",
    "__ESBMC_alloc_size",
    "stdin",
    "stdout",
    "stderr",
    "sys_nerr",
    "__ESBMC_atexit_count",
    "__ESBMC_atexit_registered",
    "__ESBMC_stdlib_atexit_key",
    "indexOfThread",
    "indexOfBlock"};
  return names.contains(name.as_string());
}

// The members of a library class are not checked: every access to one would add
// a context switch, and a program that uses the class has many.
bool rw_sett::is_untracked(const irep_idt &name) const
{
  if (name != "this" && name != "operator=::ref")
    return is_untracked_global(name);
  const symbolt *function = ns.lookup(target->function);
  return function && file_operations::is_model_source(
                       function->location.get_file().as_string());
}

// Follow pointer arithmetic and typecasts down to the pointer or array an
// address expression is based on (`A + i` -> A, `(T *)p` -> p).
static expr2tc pointer_base(expr2tc e)
{
  while (true)
  {
    if (is_typecast2t(e))
      e = to_typecast2t(e).from;
    else if (is_add2t(e))
      // pointer +/- integer offset: keep following the pointer-typed operand
      e = is_pointer_type(to_add2t(e).side_1->type) ? to_add2t(e).side_1
                                                    : to_add2t(e).side_2;
    else if (is_sub2t(e))
      e = to_sub2t(e).side_1;
    else
      return e;
  }
}

// The object `*ptr` accesses when ptr is formed from its address, e.g. `x` in
// the byte-wise access `*(char *)&x`; nil otherwise.
static expr2tc addressed_object(const expr2tc &ptr)
{
  const expr2tc base = pointer_base(ptr);
  return is_address_of2t(base) ? to_address_of2t(base).ptr_obj : expr2tc();
}

// C11 §5.1.2.4p4: concurrent accesses to _Atomic objects are not data races.
// irep2 has no atomic-type node (see the FIXME in clang_c_convert's Atomic
// case), so the `#atomic` flag survives only on legacy types. Rebuild the
// legacy type of the lvalue `e` from the symbol table, setting `atomic` when it
// or an object containing it is _Atomic. An _Atomic pointer does not make its
// pointee atomic. Returns a nil type when the type cannot be recovered.
static typet
lvalue_legacy_type(const expr2tc &e, const namespacet &ns, bool &atomic)
{
  typet t;
  if (is_symbol2t(e))
  {
    const symbolt *s = ns.lookup(to_symbol2t(e).thename);
    if (s)
      t = s->get_type();
  }
  else if (is_member2t(e))
  {
    const typet src =
      ns.follow(lvalue_legacy_type(to_member2t(e).source_value, ns, atomic));
    if (src.is_struct() || src.is_union())
      t = to_struct_union_type(src).get_component(to_member2t(e).member).type();
  }
  else if (is_index2t(e))
  {
    const typet src =
      ns.follow(lvalue_legacy_type(to_index2t(e).source_value, ns, atomic));
    if (src.is_array())
      t = src.subtype();
  }
  else if (is_dereference2t(e))
  {
    bool pointer_atomic = false;
    const typet src = ns.follow(lvalue_legacy_type(
      pointer_base(to_dereference2t(e).value), ns, pointer_atomic));
    if (src.is_array() || src.is_pointer())
      t = src.subtype();
    // An access cast to another type, as in container_of, is not one to the
    // pointee.
    if (
      t.is_not_nil() &&
      ns.follow(migrate_type(ns.follow(t))) != ns.follow(e->type))
      t = typet();
  }
  atomic = atomic || t.get_bool("#atomic");
  return t;
}

bool accesses_atomic_object(const expr2tc &access, const namespacet &ns)
{
  bool atomic = false;
  lvalue_legacy_type(access, ns, atomic);
  return atomic;
}

bool call_runs_body(const expr2tc &code, const namespacet &ns)
{
  const code_function_call2t &call = to_code_function_call2t(code);
  if (!is_symbol2t(call.function))
    return true;
  // k-induction calls __ESBMC_havoc_object, which has no symbol when the
  // library that declares it is not linked (--no-library, a build without the
  // 32-bit library).
  const symbolt *callee = ns.lookup(to_symbol2t(call.function).thename);
  return callee && !callee->get_value().is_nil();
}

expr2tc race_byte_index()
{
  return symbol2tc(size_type2(), "race_check::byte_index");
}

// Record an access to the byte `index` of the memory at ptr, which happens when
// `condition` holds (always when it is nil).
void rw_sett::access_byte(
  const expr2tc &ptr,
  const expr2tc &index,
  const expr2tc &condition,
  bool r,
  bool w)
{
  if (!is_pointer_type(ptr))
    return;

  const type2tc byte = get_uint8_type();
  const type2tc byte_ptr = pointer_type2tc(byte);
  const expr2tc base = typecast2tc(byte_ptr, ptr);
  guard2tc guard;
  if (!is_nil_expr(condition))
    guard.add(condition);

  guarded = true;
  read_write_rec(
    dereference2tc(byte, base),
    r,
    w,
    "",
    guard,
    dereference2tc(byte, add2tc(byte_ptr, base, index)));
  guarded = false;
}

// Symex runs these functions as intrinsics, so no instruction shows the memory
// they access.
void rw_sett::memory_function(const code_function_call2t &call)
{
  static const std::string prefix = "c:@F@__ESBMC_";
  const std::string id = id2string(to_symbol2t(call.function).thename);
  if (!id.starts_with(prefix) || call.operands.size() != 3)
    return;

  const std::string name = id.substr(prefix.size());
  const expr2tc length = typecast2tc(size_type2(), call.operands[2]);
  const expr2tc in_range = lessthan2tc(race_byte_index(), length);

  if (name == "memcpy" || name == "memmove")
  {
    access_byte(call.operands[1], race_byte_index(), in_range, true, false);
    access_byte(call.operands[0], race_byte_index(), in_range, false, true);
  }
  else if (name == "memset")
    access_byte(call.operands[0], race_byte_index(), in_range, false, true);
  else if (name == "memcmp")
  {
    access_byte(call.operands[0], race_byte_index(), in_range, true, false);
    access_byte(call.operands[1], race_byte_index(), in_range, true, false);
  }
  else if (name == "memchr")
  {
    // C17 7.24.5.1p2: memchr stops at the first match, so only the first byte
    // is sure to be read.
    const expr2tc zero = gen_zero(size_type2());
    access_byte(call.operands[0], zero, notequal2tc(length, zero), true, false);
  }
}

// The positions, among the arguments after the format, of the strings that
// printf reads. Stops at a conversion it does not know.
static std::vector<size_t> string_arguments(const std::string &format)
{
  std::vector<size_t> result;
  size_t arg = 0;
  for (size_t i = 0; (i = format.find('%', i)) != std::string::npos; ++i)
  {
    const size_t conversion =
      format.find_first_not_of("-+ #0123456789.*hljztLq'", i + 1);
    if (conversion == std::string::npos)
      break;
    const std::string flags = format.substr(i + 1, conversion - i - 1);
    i = conversion;
    arg += std::count(flags.begin(), flags.end(), '*');
    if (format[i] == '%')
      continue;
    if (!std::string("diouxXeEfFgGaAcCsSpnm").contains(format[i]))
      break;
    // A precision can be 0, and then the string is not read.
    if ((format[i] == 's' || format[i] == 'S') && !flags.contains('.'))
      result.push_back(arg);
    if (format[i] != 'm')
      ++arg;
  }
  return result;
}

// Only the first byte of a string is recorded: it is the only one that is
// accessed whatever the string's length.
void rw_sett::printf_strings(const code_printf2t &code)
{
  const std::vector<expr2tc> &ops = code.operands;
  const size_t format_index = printf_format_index(code.kind);
  if (ops.size() <= format_index)
    return;

  const expr2tc zero = gen_zero(size_type2());
  const expr2tc &format = get_base_object(ops[format_index]);
  if (!is_constant_string2t(format))
    access_byte(ops[format_index], zero, expr2tc(), true, false);
  else if (!takes_va_list(code.kind))
    for (size_t arg :
         string_arguments(id2string(to_constant_string2t(format).value)))
      if (format_index + 1 + arg < ops.size())
        access_byte(ops[format_index + 1 + arg], zero, expr2tc(), true, false);

  switch (code.kind)
  {
  case printf_kindt::SPRINTF:
  case printf_kindt::VSPRINTF:
    access_byte(ops[0], zero, expr2tc(), false, true);
    break;
  case printf_kindt::SNPRINTF:
  case printf_kindt::VSNPRINTF:
    access_byte(
      ops[0], zero, notequal2tc(ops[1], gen_zero(ops[1]->type)), false, true);
    break;
  default:
    break;
  }
}

// In C the statement `x;` reads x (C17 6.3.2.1p2). In C++ it only evaluates
// which object x names, unless x is volatile ([expr.context]p2).
void rw_sett::discarded_value(const expr2tc &expr, bool is_cpp)
{
  if (is_cpp && is_code_comma2t(expr))
  {
    discarded_value(to_code_comma2t(expr).side_1, is_cpp);
    discarded_value(to_code_comma2t(expr).side_2, is_cpp);
  }
  else if (
    is_cpp && (is_symbol2t(expr) || is_member2t(expr) || is_index2t(expr) ||
               is_dereference2t(expr)))
    read_rec(address_of2tc(expr->type, expr));
  else
    read_rec(expr);
}

void rw_sett::compute(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return;

  const goto_programt::instructiont &instruction = *target;

  switch (expr->expr_id)
  {
  case expr2t::code_assign_id:
  {
    const code_assign2t &code = to_code_assign2t(expr);
    assign(code.target, code.source);
    break;
  }
  case expr2t::code_printf_id:
    for (const expr2tc &op : to_code_printf2t(expr).operands)
      read_rec(op);
    printf_strings(to_code_printf2t(expr));
    break;
  case expr2t::code_expression_id:
  {
    const symbolt *function = ns.lookup(instruction.function);
    discarded_value(
      to_code_expression2t(expr).operand, function && function->mode == "C++");
    break;
  }
  case expr2t::code_return_id:
    read_rec(to_code_return2t(expr).operand);
    break;
  case expr2t::code_function_call_id:
  {
    const code_function_call2t &code = to_code_function_call2t(expr);
    read_write_rec(code.ret, false, true, "", guard2tc(), expr2tc());
    // An indirect call through a global function pointer reads that pointer to
    // resolve its target (the call target is `*fp`, not a function symbol). If
    // the pointer is shared, the read can race with a concurrent write, e.g.
    // `fp = f2` under a different lock (issue #4425). Record that read, keyed
    // on the pointer object itself (&fp) so it aliases the write `fp = ...` --
    // reading the dereference would key on the pointee `&(*fp)` and miss it.
    //
    // Restrict this to a plain pointer *variable* (`*fp`, or a cast of one such
    // as `*(fn_t)fp`, where fp is a symbol). Function pointers reached through
    // an aggregate (`*s.fp`, `*tbl[i]`) are in practice internal dispatch
    // tables -- e.g. the CUDA kernel-launch structs `dev_*.func` in
    // call_kernel.h, or the pthread cleanup stack -- written before the threads
    // that read them are even spawned, so they never race. Recording those
    // reads only inserts spurious yield() interleaving points that dilute
    // context-bounded search and hide real races; this mirrors the restriction
    // collect_thread_escaped_locals applies to address-taken locals for the
    // same reason. A direct call names a function symbol (code, not data) and
    // is left to the body-less-call branch below.
    if (is_dereference2t(code.function))
    {
      // Peel casts so a cast-wrapped pointer variable is still recognised, but
      // stop at the first aggregate/computed node so dispatch tables stay out.
      expr2tc target = to_dereference2t(code.function).value;
      while (is_typecast2t(target))
        target = to_typecast2t(target).from;
      if (is_symbol2t(target))
        read_rec(target);
    }
    // For function calls, we first check to see if the function has a body
    // available, and if so, we skip it because we also check inside the
    // function. If not, we need to check these args.
    if (is_symbol2t(code.function))
    {
      if (
        !call_runs_body(expr, ns) ||
        to_symbol2t(code.function).thename == "c:@F@__VERIFIER_assert")
        for (const expr2tc &arg : code.operands)
        {
          if (is_address_of2t(arg))
            read_rec(to_address_of2t(arg).ptr_obj);
          else
            read_rec(arg);
        }
      memory_function(code);
    }
    break;
  }
  default:
    if (
      instruction.is_goto() || instruction.is_assert() ||
      instruction.is_assume())
      read_rec(expr);
  }
}

void rw_sett::assign(const expr2tc &lhs, const expr2tc &rhs)
{
  read_rec(rhs);
  if (is_code_printf2t(rhs))
    printf_strings(to_code_printf2t(rhs));
  read_write_rec(lhs, false, true, "", guard2tc(), expr2tc());
}

// The FP nodes carry __ESBMC_rounding_mode as an extra operand that the legacy
// exprt form did not expose positionally, so a foreach_operand walk would
// register the rounding mode as a shared object. Return the value operands
// alone, or nothing when expr is not one of those nodes.
static std::vector<expr2tc> ieee_value_operands(const expr2tc &expr)
{
  if (is_ieee_add2t(expr))
    return {to_ieee_add2t(expr).side_1, to_ieee_add2t(expr).side_2};
  if (is_ieee_sub2t(expr))
    return {to_ieee_sub2t(expr).side_1, to_ieee_sub2t(expr).side_2};
  if (is_ieee_mul2t(expr))
    return {to_ieee_mul2t(expr).side_1, to_ieee_mul2t(expr).side_2};
  if (is_ieee_div2t(expr))
    return {to_ieee_div2t(expr).side_1, to_ieee_div2t(expr).side_2};
  if (is_ieee_rem2t(expr))
    return {to_ieee_rem2t(expr).side_1, to_ieee_rem2t(expr).side_2};
  if (is_ieee_fma2t(expr))
    return {
      to_ieee_fma2t(expr).value_1,
      to_ieee_fma2t(expr).value_2,
      to_ieee_fma2t(expr).value_3};
  if (is_ieee_sqrt2t(expr))
    return {to_ieee_sqrt2t(expr).value};
  return {};
}

static expr2tc
replace_subexpr(const expr2tc &e, const expr2tc &from, const expr2tc &to)
{
  if (is_nil_expr(e))
    return e;
  if (e == from)
    return to;
  expr2tc copy = e;
  copy->Foreach_operand(
    [&](expr2tc &op) { op = replace_subexpr(op, from, to); });
  return copy;
}

bool rw_sett::may_change_unreported(const expr2tc &expr) const
{
  if (is_nil_expr(expr))
    return false;

  expr2tc selector;
  if (is_index2t(expr))
    selector = to_index2t(expr).index;
  else if (is_dereference2t(expr))
    selector = to_dereference2t(expr).value;
  if (!is_nil_expr(selector))
  {
    rw_sett probe(ns, target, shared_locals);
    probe.read_rec(selector);
    if (!probe.entries.empty())
      return true;
  }

  if (accesses_atomic_object(expr, ns))
    return true;

  bool result = false;
  expr->foreach_operand(
    [&](const expr2tc &op) { result = result || may_change_unreported(op); });
  return result;
}

rw_sett::entryt &rw_sett::find_or_add_entry(
  const irep_idt &object,
  const expr2tc &access,
  const guard2tc &guard)
{
  const auto range = entries.equal_range(object);
  for (auto it = range.first; it != range.second; ++it)
    if (it->second.original_expr == access && it->second.guard == guard)
      return it->second;

  entryt entry;
  entry.object = object;
  entry.original_expr = access;
  entry.guard = guard;
  return entries.emplace(object, entry)->second;
}

void rw_sett::read_write_rec(
  const expr2tc &expr,
  bool r,
  bool w,
  const std::string &suffix,
  const guard2tc &guard,
  const expr2tc &original_expr,
  bool dereferenced)
{
  if (is_nil_expr(expr))
    return;

  const expr2tc &access = is_nil_expr(original_expr) ? expr : original_expr;

  if (is_symbol2t(expr))
  {
    const symbol2t &symbol_expr = to_symbol2t(expr);

    const symbolt *symbol = ns.lookup(symbol_expr.thename);
    // irep2 represents synthetic pointer constants (notably the NULL pointer)
    // as a symbol2t with no namespace entry; the legacy exprt form was a
    // constant_exprt, which never reached this symbol path. Skip them so we do
    // not register a bogus race object (and later take its address).
    if (!symbol)
      return;

    // Python module-level globals carry static_lifetime=false to keep
    // them out of the C-side static-init pass (their values double as
    // const-prop snapshots in the Python frontend). The Python frontend
    // sets file_local=false on them so this filter recognises them
    // as race-eligible shared state.
    const bool python_global = symbol->mode == "Python" && !symbol->file_local;
    // A non-static local or a thread-local whose address is taken may alias a
    // pointer passed to another thread (e.g. via pthread_create), so a direct
    // access to it by name is still race-relevant (issues #4424, #13749).
    const bool address_escaped =
      shared_locals && shared_locals->contains(symbol_expr.thename);
    if (
      !address_escaped &&
      ((!symbol->static_lifetime && !dereferenced && !python_global) ||
       symbol->is_thread_local))
    {
      return; // ignore for now
    }

    if (is_untracked(symbol->name))
      return; // ignore for now

    // The accessed object is original_expr when this symbol only names its
    // base, e.g. `A[i]` with `_Atomic int *A` (#4431) or `s.f`. An _Atomic
    // variable is never accessed non-atomically, so it needs no race flag. An
    // atomic member or element shares bytes with plain accesses to its
    // container, so it keeps its flag and only skips its own assertion.
    const bool atomic = accesses_atomic_object(access, ns);
    if (atomic && is_nil_expr(original_expr))
      return;

    irep_idt object = id2string(symbol_expr.thename) + suffix;

    entryt &entry = find_or_add_entry(object, access, guard);
    entry.r = entry.r || r;
    entry.w = entry.w || w;
    entry.deref = dereferenced;
    entry.atomic = atomic;
    entry.guarded = guarded;
  }
  else if (is_member2t(expr))
  {
    const member2t &member = to_member2t(expr);
    read_write_rec(
      member.source_value,
      r,
      w,
      "." + id2string(member.member) + suffix,
      guard,
      access,
      dereferenced);
  }
  else if (is_index2t(expr))
  {
    read_write_rec(
      to_index2t(expr).source_value, r, w, suffix, guard, access, dereferenced);
  }
  else if (is_dereference2t(expr))
  {
    const expr2tc &ptr = to_dereference2t(expr).value;
    read_write_rec(ptr, r, w, suffix, guard, access, true);
    read_write_rec(
      addressed_object(ptr), r, w, suffix, guard, access, dereferenced);
  }
  else if (is_address_of2t(expr))
  {
    // Taking an address neither reads nor writes the pointee, but forming
    // `&p->m` or `&a[i]` still reads `p` and `i` (C11 6.5.3.2p3).
    expr2tc obj = to_address_of2t(expr).ptr_obj;
    while (is_member2t(obj) || is_index2t(obj) || is_typecast2t(obj))
    {
      if (is_member2t(obj))
        obj = to_member2t(obj).source_value;
      else if (is_index2t(obj))
      {
        read_rec(to_index2t(obj).index, guard, original_expr);
        obj = to_index2t(obj).source_value;
      }
      else
        obj = to_typecast2t(obj).from;
    }
    if (is_dereference2t(obj))
      read_rec(to_dereference2t(obj).value, guard, original_expr);
  }
  else if (is_if2t(expr))
  {
    const if2t &if_expr = to_if2t(expr);
    read_rec(if_expr.cond, guard, expr2tc());

    // Each branch is accessed through the enclosing selectors, so the
    // accessed object is original_expr with the conditional replaced by it.
    guard2tc true_guard(guard);
    true_guard.add(if_expr.cond);
    read_write_rec(
      if_expr.true_value,
      r,
      w,
      suffix,
      true_guard,
      replace_subexpr(original_expr, expr, if_expr.true_value),
      dereferenced);

    guard2tc false_guard(guard);
    false_guard.add(not2tc(if_expr.cond));
    read_write_rec(
      if_expr.false_value,
      r,
      w,
      suffix,
      false_guard,
      replace_subexpr(original_expr, expr, if_expr.false_value),
      dereferenced);
  }
  else if (is_and2t(expr) || is_or2t(expr))
  {
    // The right operand is evaluated only when the left one does not decide
    // the result (C11 6.5.13p4, 6.5.14p4).
    const expr2tc &lhs = *expr->get_sub_expr(0);
    const expr2tc &rhs = *expr->get_sub_expr(1);
    read_write_rec(lhs, r, w, suffix, guard, original_expr, dereferenced);

    guard2tc rhs_guard(guard);
    rhs_guard.add(is_and2t(expr) ? lhs : not2tc(lhs));
    read_write_rec(rhs, r, w, suffix, rhs_guard, original_expr, dereferenced);
  }
  else if (is_typecast2t(expr) || is_nearbyint2t(expr))
  {
    // Floating-point typecast/nearbyint carry __ESBMC_rounding_mode as an
    // extra operand that the legacy exprt form does not expose positionally.
    // Recurse only into the value operand so the operand walk matches the
    // pre-migration behaviour (and does not register the rounding mode as a
    // shared object). A genuine read/write of the rounding-mode global still
    // reaches the symbol path via assign()/read_rec().
    const expr2tc &from = is_typecast2t(expr) ? to_typecast2t(expr).from
                                              : to_nearbyint2t(expr).from;
    read_write_rec(from, r, w, suffix, guard, original_expr, dereferenced);
  }
  else if (
    std::vector<expr2tc> values = ieee_value_operands(expr); !values.empty())
  {
    for (const expr2tc &v : values)
      read_write_rec(v, r, w, suffix, guard, original_expr, dereferenced);
  }
  else
  {
    expr->foreach_operand([&](const expr2tc &op) {
      read_write_rec(op, r, w, suffix, guard, original_expr, dereferenced);
    });
  }
}
