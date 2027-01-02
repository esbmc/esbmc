
#include "irep2/irep2_utils.h"
#include <util/config/config.h>
#include <util/irep/migrate.h>
#include <ac_config.h>

#include <cassert>
#include <functional>
#include <goto-programs/destructor.h>
#include <goto-programs/goto_convert_class.h>
#include <regex>
#include <util/arith/arith_tools.h>
#include <util/base/filesystem.h>
#include <util/lang/c_types.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <util/irep/location.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/base/prefix.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/expr/string_constant.h>
#include <util/expr/type_byte_size.h>

// Simplify a legacy exprt via the IREP2 simplifier. The legacy CBMC
// simplifier (util/simplify_expr) is being retired
// (docs/roadmap/irep2-migration.md Part II Phase 2.2); these alloc-size sites
// still operate on exprt, so they round-trip through migrate.
// Behaviour-equivalent for the constant / typecast-of-constant folds these
// sites need (typecast2t::do_simplify folds (size_t)C to a constant exactly as
// the legacy simplifier did).
static void simplify_via_irep2(exprt &e)
{
  expr2tc tmp;
  migrate_expr(e, tmp);
  simplify(tmp);
  e = migrate_expr_back(tmp);
}

static void get_string_constant(const exprt &expr, std::string &the_string)
{
  if (expr.id() == "typecast" && expr.operands().size() == 1)
  {
    get_string_constant(expr.op0(), the_string);
    return;
  }

  if (
    !expr.is_address_of() || expr.operands().size() != 1 ||
    !expr.op0().is_index() || expr.op0().operands().size() != 2)
  {
    // Only the assertion's description is read from here, so a message built
    // at runtime is not an error: the caller falls back to printing the guard.
    // Name the location rather than dumping the expression tree — the dump was
    // pages of irep for a benign case, and it is the source line the user needs
    // (#1557).
    const locationt &loc = expr.find_location();
    log_warning(
      "assertion description at {} is not a string literal; reporting the "
      "guard instead",
      loc.is_nil() ? std::string("unknown location") : loc.as_string());
    return;
  }

  const exprt &string = expr.op0().op0();
  irep_idt v = string.value();
  if (string.id() == "string-constant")
    try
    {
      v = to_string_constant(string).mb_value();
    }
    catch (const string_constantt::mb_conversion_error &e)
    {
      log_warning("{}", e.what());
    }

  the_string.append(v.as_string());
}

// Recover the measured type T from a sizeof(T) node, peeling any surrounding
// typecast. Returns a nil type if `src` is not (a cast of) a sizeof node
// (esbmc/esbmc#5337). T rides as the type of the node's first (type_exprt)
// operand; a second operand may carry the byte-size value.
static typet sizeof_measured_type(const exprt &src)
{
  const exprt *e = &src;
  while (e->id() == "typecast" && e->operands().size() == 1)
    e = &e->op0();
  if (e->id() == "sizeof" && !e->operands().empty())
    return e->op0().type();
  return static_cast<const typet &>(get_nil_irep());
}

static void get_alloc_type_rec(
  const exprt &src,
  typet &type,
  exprt &size,
  bool is_mul = false)
{
  // A (possibly typecast-wrapped) sizeof(T) outside a multiplication sets the
  // allocated element type T. The typecast is peeled only in service of
  // reaching the sizeof — a cast around a non-sizeof size operand (e.g. the
  // (size_t)(-4) of malloc(-4)) is left intact, so its size_t reconciliation
  // survives into `size`. Inside `n * sizeof(T)` the product is treated as a
  // raw byte count and the allocated type stays char, matching the historical
  // behaviour (esbmc/esbmc#5337).
  if (!is_mul)
  {
    typet measured = sizeof_measured_type(src);
    if (measured.is_not_nil())
    {
      type = std::move(measured);
      return;
    }
  }

  if (src.id() == "*")
  {
    // Mark as multiplication context and recurse
    for (const auto &operand : src.operands())
    {
      get_alloc_type_rec(operand, type, size, true);
    }
  }
  else
    size.copy_to_operands(src);
}

static void get_alloc_type(const exprt &src, typet &type, exprt &size)
{
  type.make_nil();
  size.make_nil();

  bool is_mul = (src.id() == "*");

  get_alloc_type_rec(src, type, size, is_mul);

  if (type.is_nil())
    type = char_type();

  if (size.has_operands())
  {
    if (size.operands().size() == 1)
    {
      exprt tmp;
      tmp.swap(size.op0());
      size.swap(tmp);
    }
    else
    {
      size.id("*");
      size.type() = size.op0().type();
    }
  }
}

void goto_convertt::get_alloc_size(typet &alloc_type, exprt &alloc_size)
{
  if (alloc_size.is_nil())
    alloc_size = from_integer(1, size_type());

  if (alloc_type.is_nil())
    alloc_type = char_type();

  if (alloc_type.id() == "symbol")
    alloc_type = ns.follow(alloc_type);

  if (alloc_size.type() != size_type())
  {
    alloc_size.make_typecast(size_type());
    simplify_via_irep2(alloc_size);
  }
}

void goto_convertt::emit_assert_fail_noreturn(
  const locationt &location,
  goto_programt &dest)
{
  // __assert_fail / __assert_rtn / FreeBSD __assert / _wassert are
  // __noreturn.  Under --no-assertions the family-specific ASSERT false
  // is suppressed, leaving symex to fall through past the call --- which
  // is unsound for end-of-main memory-property walkers (valid-memsafety
  // / valid-memcleanup spuriously report "forgotten memory" on
  // post-noreturn paths --- see #4441).
  //
  // Gate the noreturn truncation on --memory-leak-check: it is the
  // property set whose end-of-main walker is sensitive to fall-through
  // past noreturn calls.  Other --no-assertions clients
  // (--data-races-check-only, --overflow-check, plain --no-assertions)
  // intentionally treat the assertion as fully suppressed and need the
  // call to remain a no-op --- otherwise the implicit ASSUME false
  // silently turns user assert(cond) into assume(cond), pruning paths
  // where cond is false and hiding bugs that manifest on those paths
  // (e.g. SV-COMP no-data-race qw2004-2 / mcslock --- see #4442 review).
  if (!config.options.get_bool_option("memory-leak-check"))
    return;

  // Mirror abort()'s body in src/c2goto/library/stdlib.c: only invoke
  // the leak walker when abnormal-termination leak checks are enabled.
  // --no-abnormal-memory-leak is what SV-COMP's valid-memsafety wrapper
  // sets to keep leaks-on-abort/__assert_fail out of the verdict;
  // valid-memcleanup leaves it unset, so the walker fires there.
  if (!config.options.get_bool_option("no-abnormal-memory-leak"))
  {
    const symbolt *s = context.find_symbol("c:@F@__ESBMC_memory_leak_checks");
    if (s != nullptr)
    {
      code_function_callt call;
      call.function() = symbol_expr(*s);
      call.location() = location;
      do_function_call(
        call.lhs(), call.function(), call.arguments(), location, dest);
    }
  }

  // ASSUME false truncates the post-noreturn path so the end-of-main
  // walker sees only paths that genuinely reached the end of main.
  goto_programt::targett a = dest.add_instruction(ASSUME);
  a->guard = gen_false_expr();
  a->location = location;
  a->location.user_provided(true);
}

/// Under --termination a failed assertion still ends the program, which the
/// divergence check (make_divergence_program) needs to see. Symex skips these
/// user assertions under --no-assertions, so the verdict is unchanged.
bool goto_convertt::keeps_skipped_assertions() const
{
  return options.get_bool_option("termination");
}

void goto_convertt::do_esbmc_assert(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest,
  const std::string &base_name)
{
  if (arguments.empty() || arguments.size() > 2)
  {
    log_error("`{}' expected to have one or two arguments", base_name);
    abort();
  }

  const bool is_witness = base_name == "__ESBMC_witness_assert";
  if (
    options.get_bool_option("no-assertions") && !is_witness &&
    !keeps_skipped_assertions())
    return;

  goto_programt::targett t = dest.add_instruction(ASSERT);
  migrate_expr(arguments[0], t->guard);

  std::string description;
  if (arguments.size() == 1)
    description = "ESBMC assertion";
  else
    get_string_constant(arguments[1], description);

  t->location = function.location();
  t->location.user_provided(!is_witness);
  t->location.property(is_witness ? "witness-invariant" : "assertion");
  t->location.comment(description);

  if (lhs.is_not_nil())
  {
    log_error("{} expected not to have LHS", base_name);
    abort();
  }
}

void goto_convertt::do_assert_fail(
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest,
  const irep_idt &base_name,
  std::size_t arity,
  std::size_t expr_arg)
{
  if (arguments.size() != arity)
  {
    log_error(
      "`{}' expected to have {} arguments", id2string(base_name), arity);
    abort();
  }

  std::string description = "assertion ";
  get_string_constant(arguments[expr_arg], description);

  if (options.get_bool_option("no-assertions"))
  {
    emit_assert_fail_noreturn(function.location(), dest);
    if (!keeps_skipped_assertions())
      return;
  }

  goto_programt::targett t = dest.add_instruction(ASSERT);
  t->guard = gen_false_expr();
  t->location = function.location();
  t->location.user_provided(true);
  t->location.property("assertion");
  t->location.comment(description);
}

void goto_convertt::do_printf(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest,
  const std::string &bs_name)
{
  exprt printf_code(
    "sideeffect", static_cast<const typet &>(function.type().return_type()));

  printf_code.statement("printf");

  printf_code.operands() = arguments;
  printf_code.location() = function.location();
  printf_code.base_name(bs_name);

  if (lhs.is_not_nil())
  {
    code_assignt assignment(lhs, printf_code);
    assignment.location() = function.location();
    copy(assignment, ASSIGN, dest);
  }
  else
  {
    printf_code.id("code");
    printf_code.type() = typet("code");
    copy(to_code(printf_code), OTHER, dest);
  }
}

void goto_convertt::do_atomic_begin(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  if (lhs.is_not_nil())
  {
    log_error("atomic_begin does not expect an LHS");
    abort();
  }

  if (!arguments.empty())
  {
    log_error("atomic_begin takes zero argument");
    abort();
  }

  // We should allow a context switch to happen before synchronization points.
  // In particular, here we force a context switch to happen before an atomic
  // block via the intrinsic function __ESBMC_yield();
  if (
    function.location().function() != "pthread_create" &&
    function.location().function() != "pthread_join_noswitch" &&
    function.location().function() != "pthread_trampoline" &&
    !config.options.get_bool_option("data-races-check-only"))
  {
    code_function_callt call;
    call.function() = symbol_expr(*context.find_symbol("c:@F@__ESBMC_yield"));
    do_function_call(
      call.lhs(), call.function(), call.arguments(), function.location(), dest);
  }

  goto_programt::targett t = dest.add_instruction(ATOMIC_BEGIN);
  t->location = function.location();
}

void goto_convertt::do_atomic_end(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  if (lhs.is_not_nil())
  {
    log_error("atomic_end does not expect an LHS");
    abort();
  }

  if (!arguments.empty())
  {
    log_error("atomic_end takes no arguments");
    abort();
  }

  goto_programt::targett t = dest.add_instruction(ATOMIC_END);
  t->location = function.location();
}

/// Rust's global allocator aligns an object only as the request asks, so its
/// calls of malloc and realloc end in the alignment. C's take none.
static void set_requested_alignment(
  exprt &allocation,
  const exprt::operandst &arguments,
  std::size_t position)
{
  if (config.language.lid == language_idt::RUST && arguments.size() > position)
    allocation.add("alloc_alignment") = arguments[position];
}

void goto_convertt::do_mem(
  bool is_malloc,
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  std::string func = is_malloc ? "malloc" : "alloca";

  locationt location = function.location();

  // Symex ends an alloca's storage with its frame by recognising the
  // `return_value$_<callee>$N` temp, which `p = alloca(n);` would bypass
  // (#8709). The models' __ESBMC_alloca outlives its frame (#8691).
  const std::string callee =
    is_malloc ? "" : id2string(ns.lookup(function.identifier())->name);
  if (!is_malloc && callee != "__ESBMC_alloca")
  {
    const std::string frame_temp = "return_value$_" + callee + "$";
    const symbolt *lhs_sym =
      lhs.is_symbol() ? ns.lookup(lhs.identifier()) : nullptr;
    if (!lhs_sym || !has_prefix(id2string(lhs_sym->name), frame_temp))
    {
      const typet ptr_type = pointer_typet(empty_typet());
      exprt temp = symbol_exprt(
        tmp_symbol.new_symbol(context, ptr_type, frame_temp).id, ptr_type);
      do_mem(is_malloc, temp, function, arguments, dest);
      if (lhs.is_not_nil())
        copy(code_assignt(lhs, typecast_exprt(temp, lhs.type())), ASSIGN, dest);
      return;
    }
  }

  // `malloc(n);` with the result discarded still allocates, and the storage is
  // unreachable the moment the statement ends -- exactly what
  // --memory-leak-check exists to report. Dropping the call made that leak
  // invisible, so allocate into a temporary instead (#822). The result type is
  // the allocator's own; the object's type and size ride on the side effect
  // below, so nothing downstream depends on it.
  exprt target = lhs;
  if (target.is_nil())
  {
    const typet ptr_type = pointer_typet(empty_typet());
    target = symbol_exprt(new_tmp_symbol(ptr_type).id, ptr_type);
  }

  // get alloc type and size
  typet alloc_type;
  exprt alloc_size;

  get_alloc_type(arguments[0], alloc_type, alloc_size);
  get_alloc_size(alloc_type, alloc_size);

  // produce new object

  exprt new_expr("sideeffect", target.type());
  new_expr.statement(func);
  new_expr.copy_to_operands(arguments[0]);
  new_expr.cmt_size(alloc_size);
  new_expr.cmt_type(alloc_type);
  new_expr.location() = location;
  set_requested_alignment(new_expr, arguments, 1);

  goto_programt::targett t_n = dest.add_instruction(ASSIGN);

  exprt new_assign = code_assignt(target, new_expr);
  expr2tc new_assign_expr;
  migrate_expr(new_assign, new_assign_expr);
  t_n->code = new_assign_expr;
  t_n->location = std::move(location);
}

void goto_convertt::do_alloca(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  do_mem(false, lhs, function, arguments, dest);
}

void goto_convertt::do_malloc(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  do_mem(true, lhs, function, arguments, dest);
}

void goto_convertt::do_realloc(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  assert(arguments.size() >= 2 && "realloc requires two arguments");

  // `realloc(p, n);` with the result discarded still frees p on success.
  if (lhs.is_nil())
  {
    const typet ptr_type = pointer_typet(empty_typet());
    do_realloc(
      symbol_exprt(new_tmp_symbol(ptr_type).id, ptr_type),
      function,
      arguments,
      dest);
    return;
  }

  // Create a null pointer expression (workaround for missing
  // null_pointer_exprt)
  exprt null_ptr = gen_zero(arguments[0].type());

  // Compare if the pointer is NULL
  equality_exprt is_null(arguments[0], null_ptr);

  // get alloc type and size
  typet alloc_type;
  exprt alloc_size;
  get_alloc_type(arguments[1], alloc_type, alloc_size);
  get_alloc_size(alloc_type, alloc_size);

  // Create malloc-like allocation if ptr is NULL
  side_effect_exprt malloc_expr("malloc", lhs.type());
  malloc_expr.copy_to_operands(arguments[1]); // size argument
  malloc_expr.cmt_size(alloc_size);
  malloc_expr.cmt_type(alloc_type);
  malloc_expr.location() = function.location();
  set_requested_alignment(malloc_expr, arguments, 2);

  // Create regular realloc allocation
  exprt realloc_expr("sideeffect", lhs.type());
  realloc_expr.statement("realloc");
  realloc_expr.copy_to_operands(arguments[0]);
  realloc_expr.cmt_size(arguments[1]);
  realloc_expr.location() = function.location();
  set_requested_alignment(realloc_expr, arguments, 2);

  // realloc(NULL, size) is malloc(size). Symex runs both arms of a conditional,
  // so keep the malloc only for a literal NULL: symex_realloc already gives a
  // pointer that holds NULL one fresh object, and a malloc'd one would leak.
  exprt allocation = if_exprt(is_null, malloc_expr, realloc_expr);
  simplify_via_irep2(allocation);
  if (allocation.id() == "if")
    allocation = std::move(realloc_expr);

  goto_programt::targett t_n = dest.add_instruction(ASSIGN);

  exprt new_assign = code_assignt(lhs, allocation);
  expr2tc new_assign_expr;
  migrate_expr(new_assign, new_assign_expr);
  t_n->code = new_assign_expr;
  t_n->location = function.location();
}

void goto_convertt::do_cpp_new(
  const exprt &lhs,
  const exprt &rhs,
  goto_programt &dest)
{
  if (lhs.is_nil())
  {
    // TODO
    assert(0);
  }

  // The frontend attaches the resolved allocation function when the program
  // replaced ::operator new, or the class supplied its own. Calling it is the
  // whole point: a pool allocator that hands out the same storage twice makes
  // two objects alias, which a fresh built-in allocation hides (github #6494).
  const exprt &alloc_function =
    static_cast<const exprt &>(rhs.find("alloc_function"));
  const exprt &placement = static_cast<const exprt &>(rhs.find("placement"));

  // The element count drives both the allocation size and the construction
  // loop, and `new T[f()]` evaluates f() exactly once, so evaluate it here --
  // ahead of cpp_new_initializer -- and hand the resulting side-effect-free
  // expression to both.
  exprt alloc_size;
  exprt elem_count;

  if (rhs.statement() == "cpp_new[]")
  {
    alloc_size = static_cast<const exprt &>(rhs.size_irep());
    if (alloc_size.type() != size_type())
      alloc_size.make_typecast(size_type());

    remove_sideeffects(alloc_size, dest);
    elem_count = alloc_size;

    // jmorse: multiply alloc size by size of subtype.
    type2tc subtype = migrate_type(ns.follow(rhs.type().subtype()));
    expr2tc alloc_units;
    migrate_expr(alloc_size, alloc_units);

    BigInt sz = type_byte_size(subtype, &ns);
    expr2tc sz_expr = constant_int2tc(size_type2(), sz);
    expr2tc byte_size = mul2tc(size_type2(), alloc_units, sz_expr);
    alloc_size = migrate_expr_back(byte_size);
  }
  else
    alloc_size = from_integer(1, size_type());

  // grab initializer
  goto_programt tmp_initializer;
  // With no initializer the object is default-initialised, which leaves a
  // scalar indeterminate ([dcl.init.general]).
  if (rhs.initializer().is_not_nil())
    cpp_new_initializer(lhs, rhs, elem_count, tmp_initializer);

  if (alloc_size.is_nil())
    alloc_size = from_integer(1, size_type());

  if (alloc_size.type() != size_type())
  {
    alloc_size.make_typecast(size_type());
    simplify_via_irep2(alloc_size);
  }

  if (placement.is_not_nil())
    cpp_new_at(lhs, placement, rhs.find_location(), dest);
  else if (alloc_function.is_not_nil())
  {
    // operator new takes a byte count. alloc_size is already scaled by the
    // element size for the array form; the scalar form allocates one T.
    exprt byte_size = alloc_size;
    if (rhs.statement() == "cpp_new")
      byte_size = from_integer(
        type_byte_size(migrate_type(ns.follow(rhs.type().subtype()))),
        size_type());

    const typet &raw_type = to_code_type(alloc_function.type()).return_type();
    symbol_exprt raw(new_tmp_symbol(raw_type).id, raw_type);

    code_function_callt call;
    call.lhs() = raw;
    call.function() = alloc_function;
    call.arguments().push_back(byte_size);
    for (exprt arg :
         static_cast<const exprt &>(rhs.find("alloc_arguments")).operands())
    {
      remove_sideeffects(arg, dest);
      call.arguments().push_back(arg);
    }
    call.location() = rhs.find_location();

    goto_programt::targett t_a = dest.add_instruction(FUNCTION_CALL);
    migrate_expr(call, t_a->code);
    t_a->location = rhs.find_location();

    exprt allocated = raw;
    allocated.make_typecast(lhs.type());

    goto_programt::targett t_n = dest.add_instruction(ASSIGN);
    migrate_expr(code_assignt(lhs, allocated), t_n->code);
    t_n->location = rhs.find_location();
  }
  else
  {
    exprt new_expr("sideeffect", rhs.type());
    new_expr.statement(rhs.statement());
    new_expr.cmt_size(alloc_size);
    new_expr.location() = rhs.find_location();

    // produce new object
    goto_programt::targett t_n = dest.add_instruction(ASSIGN);
    exprt new_assign = code_assignt(lhs, new_expr);
    migrate_expr(new_assign, t_n->code);
    t_n->location = rhs.find_location();
  }

  // run initializer
  dest.destructive_append(tmp_initializer);
}

void goto_convertt::cpp_new_at(
  const exprt &lhs,
  const exprt &placement,
  const locationt &location,
  goto_programt &dest)
{
  exprt place = placement;
  remove_sideeffects(place, dest);
  place.make_typecast(lhs.type());

  goto_programt::targett t = dest.add_instruction(ASSIGN);
  migrate_expr(code_assignt(lhs, place), t->code);
  t->location = location;
}

// Locate the element constructor inside a cpp_new[] initializer, by shape.
//
// The decl-path helper (find_constructor_call in util/expr/expr_util.cpp)
// keys on the "constructor" flag, but nothing in the initializer the frontend
// builds for the array form carries it. What is there is a plain function_call
// side effect -- the element constructor, whose first argument is the `this`
// pointer -- nested inside a temporary_object of the whole array type. Match
// that shape instead, and note a temporary_object keeps its call under the
// named "initializer" sub-irep rather than in an operand.
static exprt *find_cpp_new_constructor(exprt &e)
{
  if (
    e.id() == "sideeffect" && e.statement() == "function_call" &&
    e.operands().size() == 2 && !e.op1().operands().empty())
    return &e;

  if (
    (e.id() == "sideeffect" && e.statement() == "temporary_object") &&
    (e.find("initializer").is_not_nil()))

    if (
      exprt *c =
        find_cpp_new_constructor(static_cast<exprt &>(e.add("initializer"))))
      return c;

  Forall_operands (it, e)
    if (exprt *c = find_cpp_new_constructor(*it))
      return c;

  return nullptr;
}

// The non-array type at the bottom of `type`, and how many of it one `type`
// holds. False if an array level has no constant size.
static bool
array_leaves(const namespacet &ns, const typet &type, typet &leaf, BigInt &n)
{
  const typet &t = ns.follow(type);
  if (!t.is_array())
  {
    leaf = type;
    n = 1;
    return true;
  }

  BigInt size;
  if (
    to_integer(to_array_type(t).size(), size) ||
    !array_leaves(ns, t.subtype(), leaf, n))
    return false;
  n *= size;
  return true;
}

// Zero the elements a value-initialising `new T[n]()` just allocated:
//
//   for (size_type i = 0; i < n; ++i)
//     *(lhs + i) = <zero of T>;
//
// An assignment loop rather than a memset call: n need not be a compile-time
// constant, and __ESBMC_memset falls back to a library body that is only linked
// when the program itself calls memset.
void goto_convertt::cpp_new_zero_fill(
  const exprt &lhs,
  const exprt &rhs,
  const exprt &elem_count,
  goto_programt &dest)
{
  // `new T[n][m]()` zeroes n * m leaves through a pointer to the leaf type,
  // since symex rejects a dereference that yields an array.
  typet leaf;
  BigInt stride;
  if (!array_leaves(ns, rhs.type().subtype(), leaf, stride))
    return;
  const typet &subtype = ns.follow(leaf);

  exprt base = lhs;
  exprt count = elem_count;
  if (ns.follow(rhs.type().subtype()).is_array())
  {
    base = typecast_exprt(lhs, pointer_typet(leaf));
    count = mult_exprt(elem_count, from_integer(stride, size_type()));
    count.type() = size_type();
  }

  symbol_exprt index(new_tmp_symbol(size_type()).id, size_type());

  // Pointer arithmetic on lhs, for the reason spelled out at the element
  // constructor loop below: &lhs[i] does not survive symex.
  plus_exprt element_addr(base, index);
  element_addr.type() = base.type();

  exprt element("dereference", subtype);
  element.copy_to_operands(element_addr);

  code_assignt body(element, gen_zero(subtype));
  body.location() = rhs.find_location();

  plus_exprt next(index, from_integer(1, size_type()));
  next.type() = size_type();

  code_fort loop;
  loop.init() = code_assignt(index, from_integer(0, size_type()));
  loop.cond() = binary_relation_exprt(index, "<", count);
  loop.iter() = code_assignt(index, next);
  loop.body() = std::move(body);
  loop.location() = rhs.find_location();

  convert(loop, dest);
}

// A list's elements; a string literal's are its characters and the zeros
// padding it to its array type ([dcl.init.string]/3).
static std::size_t list_size(const exprt &init)
{
  if (init.id() != "string-constant")
    return init.operands().size();
  BigInt n;
  to_integer(to_array_type(init.type()).size(), n);
  return n.to_uint64();
}

static exprt list_element(const exprt &init, std::size_t i)
{
  if (init.id() != "string-constant")
    return init.operands()[i];
  return index_exprt(
    init, from_integer(i, index_type()), init.type().subtype());
}

// Whether every nested list in `init` is spelled element by element, so
// cpp_new_store_element can reach each leaf.
static bool is_splittable_list(const namespacet &ns, const exprt &init)
{
  if (!ns.follow(init.type()).is_array())
    return true;

  typet leaf;
  BigInt n;
  if (
    (!init.is_constant() && init.id() != "array" &&
     init.id() != "string-constant") ||
    !array_leaves(ns, init.type(), leaf, n))
    return false;

  forall_operands (it, init)
    if (!is_splittable_list(ns, *it))
      return false;
  return true;
}

// The constructor call of a list element the frontend built as a temporary,
// which initialises the array element itself ([dcl.init]/17.6.1).
static exprt *element_constructor(exprt &init)
{
  if (init.id() != "sideeffect" || init.statement() != "temporary_object")
    return nullptr;

  exprt &code = static_cast<exprt &>(init.add("initializer"));
  if (code.operands().size() != 1 || !code.op0().get_bool("constructor"))
    return nullptr;
  return &code.op0();
}

// Append to `out` the code initialising the leaves `init` covers, starting
// `offset` leaves past `base`.
void goto_convertt::cpp_new_store_element(
  const exprt &base,
  const exprt &offset,
  const exprt &init,
  const locationt &location,
  const exprt &built,
  code_blockt &out)
{
  const typet &type = ns.follow(init.type());
  if (type.is_array())
  {
    typet leaf;
    BigInt stride;
    array_leaves(ns, type.subtype(), leaf, stride);
    for (std::size_t i = 0; i < list_size(init); ++i)
    {
      exprt at = plus_exprt(offset, from_integer(stride * i, size_type()));
      at.type() = size_type();
      simplify_via_irep2(at);
      cpp_new_store_element(
        base, at, list_element(init, i), location, built, out);
    }
    return;
  }

  if (built.is_not_nil())
    out.copy_to_operands(code_assignt(built, offset));

  plus_exprt element_addr(base, offset);
  element_addr.type() = base.type();

  exprt element_init = init;
  codet code;
  if (exprt *ctor = element_constructor(element_init))
  {
    ctor->op1().operands().at(0) = element_addr;
    code = code_expressiont(*ctor);
  }
  else
  {
    exprt element("dereference", base.type().subtype());
    element.copy_to_operands(element_addr);
    code = code_assignt(element, element_init);
  }
  code.location() = location;
  out.move_to_operands(code);
}

/* `new T[n]{a, b}`: the listed elements are initialised in order, each by its
 * own initializer, and the rest by the list's filler, which is zero unless the
 * frontend attached one ([dcl.init.aggr]/5). A nested list is stored leaf by
 * leaf through a pointer to the leaf type, since symex rejects a dereference
 * that yields an array. The initializer is the list decayed to
 * `&list[0]...[0]`; false for any other initializer. A non-nil `built` is set
 * to each leaf's index before it is initialised. */
bool goto_convertt::cpp_new_init_list(
  const exprt &lhs,
  const exprt &rhs,
  const exprt &decayed,
  const exprt &elem_count,
  const exprt &built,
  code_blockt &out)
{
  if (!decayed.is_address_of())
    return false;
  const exprt *init = &decayed.op0();
  while (init->is_index() && init->op1().is_zero())
    init = &init->op0();

  const typet &elem_type = ns.follow(rhs.type().subtype());
  exprt filler = static_cast<const exprt &>(rhs.find("array_filler"));
  if (filler.is_nil())
    filler = gen_zero(elem_type);

  typet leaf;
  BigInt stride;
  if (
    init == &decayed.op0() || !is_splittable_list(ns, *init) ||
    !is_splittable_list(ns, filler) ||
    !array_leaves(ns, rhs.type().subtype(), leaf, stride))
    return false;

  exprt base = lhs;
  if (elem_type.is_array())
    base = typecast_exprt(lhs, pointer_typet(leaf));
  const locationt &location = rhs.find_location();

  cpp_new_store_element(
    base, from_integer(0, size_type()), *init, location, built, out);

  symbol_exprt index(new_tmp_symbol(size_type()).id, size_type());
  exprt at = index;
  if (stride != 1)
  {
    at = mult_exprt(index, from_integer(stride, size_type()));
    at.type() = size_type();
  }
  code_blockt body;
  cpp_new_store_element(base, at, filler, location, built, body);

  plus_exprt next(index, from_integer(1, size_type()));
  next.type() = size_type();

  code_fort tail;
  tail.init() =
    code_assignt(index, from_integer(list_size(*init), size_type()));
  tail.cond() = binary_relation_exprt(index, "<", elem_count);
  tail.iter() = code_assignt(index, next);
  tail.body() = std::move(body);
  tail.location() = location;
  out.move_to_operands(tail);
  return true;
}

bool goto_convertt::user_code_throws()
{
  if (user_code_throws_cache)
    return *user_code_throws_cache;

  std::function<bool(const irept &)> throws = [&](const irept &irep) {
    const irep_idt &statement = irep.statement();
    if (statement == "cpp-throw" || statement == "cpp-catch")
      return true;
    for (const irept &sub : irep.get_sub())
      if (throws(sub))
        return true;
    for (const auto &named : irep.get_named_sub())
      if (throws(named.second))
        return true;
    return false;
  };

  bool result = false;
  context.foreach_operand([&](const symbolt &s) {
    if (
      !result && is_code_type(migrate_symbol_type(s)) &&
      !file_operations::is_bundled_source(s.location.file().as_string()))
      result = throws(s.get_value());
  });
  user_code_throws_cache = result;
  return result;
}

/* Convert the code constructing the elements of a `new T[n]`. When an element's
 * initialization exits by an exception, the elements already constructed are
 * destroyed in reverse order ([except.ctor]/3): `construction`
 * then runs in a try block whose catch-all destroys the `built` leaves before
 * `base + built`, newest first, and rethrows. */
void goto_convertt::convert_cpp_new_elements(
  const exprt &base,
  const exprt &built,
  const codet &construction,
  goto_programt &dest)
{
  // A class-typed element may lower to a temporary copied into place, which
  // must not get its own scope-exit destructor.
  const std::size_t stack_size = targets.destructor_stack.size();
  code_function_callt destructor;
  if (built.is_nil() || !get_destructor(ns, base.type().subtype(), destructor))
  {
    convert(construction, dest);
    targets.destructor_stack.resize(stack_size);
    return;
  }

  const locationt &location = construction.location();
  exprt prev("-", size_type());
  prev.copy_to_operands(built, from_integer(1, size_type()));
  plus_exprt element_addr(base, built);
  element_addr.type() = base.type();
  destructor.arguments().push_back(element_addr);

  code_blockt destroy;
  destroy.copy_to_operands(code_assignt(built, prev), destructor);
  code_whilet unwind;
  unwind.cond() =
    binary_relation_exprt(built, ">", from_integer(0, size_type()));
  unwind.body() = std::move(destroy);

  code_blockt handler;
  handler.set("exception_id", "ellipsis");
  handler.copy_to_operands(unwind, codet("cpp-throw"));

  codet guarded("cpp-catch");
  guarded.location() = location;
  guarded.copy_to_operands(construction, handler);

  code_blockt block;
  block.location() = location;
  block.copy_to_operands(
    code_assignt(built, from_integer(0, size_type())), guarded);
  convert(block, dest);
  targets.destructor_stack.resize(stack_size);
}

/// Turn the initializer of the new expression @p rhs into a statement that
/// initializes its `new_object`.
static void
initialize_new_object(const exprt &rhs, code_expressiont &initializer)
{
  // The wrap below is scalar-shaped: it assigns into a `new_object` of the
  // element type. For the array form the frontend supplies an array-typed
  // temporary_object, so wrapping it assigns a T* into a T. The cpp_new[]
  // arm retargets the element constructor itself instead (github #6584).
  const exprt &value = initializer.op0();
  if (
    rhs.statement() == "cpp_new" && value.id() == "sideeffect" &&
    value.statement() == "temporary_object" &&
    value.initializer().is_not_nil() && value.initializer().id() == "code")
  {
    // The aggregate form `new T{...}` with an initializer that reads other
    // members: build them in the new object, not in a copy.
    const exprt in_place = static_cast<const exprt &>(value.initializer());
    static_cast<exprt &>(initializer) = in_place;
  }
  else if (
    rhs.statement() != "cpp_new[]" &&
    !initializer.op0().get_bool("constructor"))
  {
    // for auto *p = Foo(3) and int *p = 3
    // constructor case:  init is Foo(&(*new_object), 3)
    // other case: init is 3,
    // we turn "3" into "*new_object = 3"
    side_effect_exprt assignment("assign");
    assignment.type() = rhs.type().subtype();

    // the new object
    exprt new_object("new_object");
    new_object.type() = rhs.type().subtype();

    assignment.move_to_operands(new_object, initializer.op0());
    initializer.expression() = assignment;
  }
}

void goto_convertt::cpp_new_initializer(
  const exprt &lhs,
  const exprt &rhs,
  const exprt &elem_count,
  goto_programt &dest)
{
  code_expressiont initializer =
    static_cast<const code_expressiont &>(rhs.initializer());
  initialize_new_object(rhs, initializer);

  // XXX jmorse, const-qual misery
  const_cast<exprt &>(rhs).remove("initializer");

  if (initializer.is_not_nil())
  {
    if (rhs.statement() == "cpp_new[]")
    {
      // The parenthesised and braced-empty forms value-initialise, which zeroes
      // every element the constructor -- if any -- does not write itself
      // ([expr.new]/24, github #6588). The frontend flags exactly those forms,
      // so plain `new T[n]` keeps its indeterminate elements.
      if (rhs.get_bool("zero_initialized"))
        cpp_new_zero_fill(lhs, rhs, elem_count, dest);

      // Construct every element: what the scalar arm below does once, done for
      // each element of the allocated array. Leaving this unimplemented meant
      // `new T[n]` ran no constructor at all, so members initialised by T's
      // constructor read back nondeterministically (github #6584). The element
      // count need not be a compile-time constant, so emit a loop rather than
      // unrolling it:
      //
      //   for (size_type i = 0; i < n; ++i)
      //     <element constructor, with `this` = lhs + i>
      // do_cpp_new already evaluated the count for the allocation; reusing it
      // is what keeps `new T[f()]` from calling f() a second time here.
      exprt count = elem_count;

      // `new T[n][m]` constructs n * m class elements: step through them
      // with a pointer to the class, not to a row.
      exprt base = lhs;
      typet leaf = rhs.type().subtype();
      while (ns.follow(leaf).is_array())
      {
        BigInt size;
        if (to_integer(to_array_type(ns.follow(leaf)).size(), size))
          return;
        count = mult_exprt(count, from_integer(size, size_type()));
        count.type() = size_type();
        leaf = ns.follow(leaf).subtype();
        base = typecast_exprt(lhs, pointer_typet(leaf));
      }

      exprt built = nil_exprt();
      if (user_code_throws())
        built = symbol_exprt(new_tmp_symbol(size_type()).id, size_type());

      code_blockt construction;
      construction.location() = rhs.find_location();
      if (
        cpp_new_init_list(
          lhs, rhs, initializer.op0(), elem_count, built, construction))
      {
        convert_cpp_new_elements(base, built, construction, dest);
        return;
      }

      exprt *ctor = find_cpp_new_constructor(initializer);
      if (ctor == nullptr)
        return;

      symbol_exprt index(new_tmp_symbol(size_type()).id, size_type());

      // The element address is plain pointer arithmetic on lhs. Building it as
      // &lhs[i] instead would not survive symex: dereference_expr_nonscalar
      // recurses into an index's source, and a pointer source is scalar, so it
      // trips the "no sudden transition back to scalars" assertion. `p[i]` in
      // user code only reaches symex as a dereference because the adjuster
      // rewrites it, and this runs after adjust.
      plus_exprt element_addr(base, index);
      element_addr.type() = base.type();

      // The frontend's initializer is shaped for the whole array: a
      // temporary_object of type T[n] wrapping the element constructor, whose
      // `this` is &new_object[0]. Lift that call out and re-point its `this`
      // at lhs + i, so each iteration constructs its own element in place.
      exprt call = *ctor;
      call.op1().operands().at(0) = element_addr;
      code_blockt body;
      if (built.is_not_nil())
        body.copy_to_operands(code_assignt(built, index));
      body.copy_to_operands(code_expressiont(call));
      body.location() = rhs.find_location();

      plus_exprt next(index, from_integer(1, size_type()));
      next.type() = size_type();

      code_fort loop;
      loop.init() = code_assignt(index, from_integer(0, size_type()));
      loop.cond() = binary_relation_exprt(index, "<", count);
      loop.iter() = code_assignt(index, next);
      loop.body() = std::move(body);
      loop.location() = rhs.find_location();
      convert_cpp_new_elements(base, built, loop, dest);
    }
    else if (rhs.statement() == "cpp_new")
    {
      exprt deref_new("dereference", ns.follow(rhs.type().subtype()));
      deref_new.copy_to_operands(lhs);
      replace_new_object(deref_new, initializer);

      // A class-typed initializer may lower to a stack temporary copied into
      // the heap object (`*new_ptr = tmp`). That temporary is a transfer
      // slot, not a C++ object: the heap object owns the constructed state
      // and is destructed via delete, so drop the scope-exit entries this
      // conversion pushes -- destructing the slot would double-count
      // (github #6075).
      std::size_t stack_size = targets.destructor_stack.size();
      convert(to_code(initializer), dest);
      targets.destructor_stack.resize(stack_size);
    }
    else
      assert(0);
  }
}

void goto_convertt::do_exit(
  const exprt &,
  const exprt &function,
  const exprt::operandst &,
  goto_programt &dest)
{
  // same as assume(false)

  goto_programt::targett t_a = dest.add_instruction(ASSUME);
  t_a->guard = gen_false_expr();
  t_a->location = function.location();
}

void goto_convertt::do_free(
  const exprt &,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  // preserve the call
  codet free_statement("free");
  free_statement.location() = function.location();
  free_statement.copy_to_operands(arguments[0]);

  goto_programt::targett t_f = dest.add_instruction(OTHER);
  migrate_expr(free_statement, t_f->code);
  t_f->location = function.location();
}

bool is_lvalue(const exprt &expr)
{
  if (expr.is_index())
    return is_lvalue(to_index_expr(expr).op0());
  if (expr.is_member())
    return is_lvalue(to_member_expr(expr).op0());
  else if (expr.is_dereference())
    return true;
  else if (expr.is_symbol())
    return true;
  else
    return false;
}

exprt make_va_list(const exprt &expr)
{
  // we first strip any typecast
  if (expr.is_typecast())
    return make_va_list(to_typecast_expr(expr).op());

  // if it's an address of an lvalue, we take that
  if (
    expr.is_address_of() && expr.operands().size() == 1 &&
    is_lvalue(expr.op0()))
    return expr.op0();

  return expr;
}

// Keep a va_start/va_copy call in the GOTO program (with no lhs) so symex
// can track which va_lists have been initialised. run_builtin intercepts
// the call; no actual function body is ever looked up.
static void emit_va_marker_call(
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  code_function_callt call;
  call.location() = function.location();
  call.function() = function;
  call.arguments() = arguments;
  goto_programt::targett t = dest.add_instruction(FUNCTION_CALL);
  migrate_expr(call, t->code);
  t->location = function.location();
}

/// The LOOP_INVARIANT instruction that carries the contract of the loop that
/// follows: the one just emitted, or a new one when this clause comes first.
static goto_programt::instructiont &loop_contract_instruction(
  goto_programt &dest,
  const locationt &location,
  const char *comment)
{
  if (
    !dest.instructions.empty() && dest.instructions.back().is_loop_invariant())
    return dest.instructions.back();
  goto_programt::targett t = dest.add_instruction(LOOP_INVARIANT);
  t->location = location;
  t->location.comment(comment);
  return *t;
}

void goto_convertt::do_loop_assigns(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  // __ESBMC_loop_assigns_impl(&expr1, &expr2, ...): loop assigns clause
  // handler Similar to __ESBMC_assigns_impl but stores targets in
  // LOOP_INVARIANT instruction for frame rule enforcement during loop
  // invariant checking.

  if (arguments.empty())
  {
    log_error("`__ESBMC_loop_assigns' expected to have at least one argument");
    abort();
  }

  if (lhs.is_not_nil())
  {
    log_error("__ESBMC_loop_assigns expected not to have LHS");
    abort();
  }

  log_debug(
    "builtin_functions",
    "Processing __ESBMC_loop_assigns with {} arguments",
    arguments.size());

  // Loop assigns can exist without invariants.
  goto_programt::instructiont *loop_inv_inst = &loop_contract_instruction(
    dest, function.location(), "loop assigns (no invariant)");

  // Process each argument: unwrap address_of and store as assigns target
  for (size_t i = 0; i < arguments.size(); ++i)
  {
    exprt actual_arg = arguments[i];

    // Strip typecast if present
    if (actual_arg.id() == "typecast" && actual_arg.operands().size() == 1)
      actual_arg = actual_arg.op0();

    // Unwrap the address_of from macro expansion: &(expr) -> expr
    if (actual_arg.id() == "address_of" && actual_arg.operands().size() == 1)
    {
      actual_arg = actual_arg.op0();
      log_debug(
        "builtin_functions",
        "  Unwrapped address_of for loop assigns target {}: {}",
        i,
        actual_arg.pretty());
    }
    else
    {
      log_warning(
        "__ESBMC_loop_assigns: unexpected argument form. "
        "Please use __ESBMC_loop_assigns(expr) where expr is an lvalue.");
    }

    // Migrate to IRep2 and store as loop assigns target
    expr2tc target_expr;
    migrate_expr(actual_arg, target_expr);
    loop_inv_inst->add_loop_assigns_target(target_expr);

    log_debug(
      "builtin_functions",
      "  Loop assigns target {}: {}",
      i,
      actual_arg.pretty());
  }
}

void goto_convertt::do_loop_decreases(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  if (arguments.size() != 1 || lhs.is_not_nil())
  {
    log_error("`__ESBMC_loop_decreases' expected one argument and no LHS");
    abort();
  }

  // Look through the conversion to the declared long long parameter, so an
  // unsigned variant keeps its type and its value.
  exprt variant = arguments.front();
  if (variant.id() == "typecast" && variant.operands().size() == 1)
    variant = variant.op0();
  expr2tc variant2;
  migrate_expr(variant, variant2);
  if (!is_bv_type(variant2))
  {
    log_error("__ESBMC_loop_decreases expects an integer expression");
    abort();
  }

  goto_programt::instructiont &contract =
    loop_contract_instruction(dest, function.location(), "loop variant");
  // A loop with a variant and no invariant is checked under the invariant 1.
  if (contract.get_loop_invariants().empty())
    contract.add_loop_invariant(gen_true_expr());
  contract.set_loop_decreases(variant2);
}

bool goto_convertt::drop_inactive_contract_clause(bool is_clause) const
{
  return is_clause && !options.contracts_enabled();
}

// A call to an annotation no mode reads: a contract clause outside contract
// mode, or a loop invariant with a side effect when nothing reads invariants.
// Dropping it leaves no FUNCTION_CALL step and no side effect of its argument;
// a call hoisted out of an invariant would run before the loop, on whatever
// its arguments then hold (#11835). The declarations remain in the
// unconditional intrinsics section so annotated files still compile.
bool goto_convertt::is_unread_annotation(
  const symbolt &function,
  const exprt::operandst &arguments) const
{
  const std::string &name = id2string(function.name);
  if (
    name == "__ESBMC_requires" || name == "__ESBMC_ensures" ||
    name == "__ESBMC_assigns_impl")
    return !options.contracts_enabled();
  // A variant is compared before and after an iteration, but a call in it
  // would run once, ahead of the loop.
  if (
    name == "__ESBMC_loop_decreases" && arguments.size() == 1 &&
    has_side_effect(arguments.front()))
  {
    log_warning(
      "__ESBMC_loop_decreases with a side effect is not supported; ignored");
    return true;
  }
  return name == "__ESBMC_loop_invariant" && arguments.size() == 1 &&
         has_side_effect(arguments.front()) && !options.loop_invariants_used();
}

// The assigns marker is an assignment, so symex reads its right-hand side. A
// whole array read through a pointer is the one rvalue dereference refuses to
// build (pointer-analysis/dereference.cpp), so carry an array target by
// address; the contracts layer strips it back off. A frame target is a place,
// and its address is the part that matters.
static exprt assigns_marker_operand(const exprt &target)
{
  if (!target.type().is_array())
    return target;
  return address_of_exprt(target);
}

/// Whether @p type is that of an allocation or deallocation function of the
/// library ([new.delete]), which takes a size, an alignment or a nothrow tag
/// after its first argument, not that of a program's own, such as
/// operator new(size_t, Arena &).
static bool is_library_allocation_function(const typet &type)
{
  const code_typet::argumentst &params = to_code_type(type).arguments();
  for (size_t i = 1; i < params.size(); i++)
  {
    // Newer versions of Clang put the class-key in the tag.
    const typet &param = params[i].type();
    if (
      param.is_pointer() &&
      param.subtype().identifier() != "tag-std::nothrow_t" &&
      param.subtype().identifier() != "tag-struct std::nothrow_t")
      return false;
  }
  return true;
}

/// Lower a direct call of the library's operator new or operator delete. An
/// operator delete frees as free() does: operator new may have allocated an
/// array of bytes, which a delete-expression must not be given. Kept out of
/// do_function_call_symbol, which is already over the complexity gate.
bool goto_convertt::do_operator_new_delete(
  const std::string &base_name,
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  const bool is_new =
    base_name == "operator new" || base_name == "operator new[]";
  if (
    !is_new && base_name != "operator delete" &&
    base_name != "operator delete[]")
    return false;

  if (!is_library_allocation_function(function.type()))
    return false;

  if (is_new)
    do_operator_new(lhs, function, arguments, dest);
  else
    do_free(lhs, function, arguments, dest);
  return true;
}

/// Lower a call to ::operator new(n) into a cpp_new side effect. The alignment
/// and the nothrow tag that may follow n do not change what is allocated.
void goto_convertt::do_operator_new(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  // do_cpp_new needs somewhere to put the pointer
  if (lhs.is_nil())
  {
    const typet &type = to_code_type(function.type()).return_type();
    symbol_exprt discarded(new_tmp_symbol(type).id, type);
    do_operator_new(discarded, function, arguments, dest);
    return;
  }

  // A byte count that is not a constant cannot be encoded in a type's
  // width, and the fallback below would model operator new(n) as a
  // *one-byte* object, reporting every in-bounds access through the returned
  // pointer as out of bounds. Allocate the n bytes the call asks for
  // instead, as an array new of unsigned char whose element count is the
  // requested size: new[] already carries a symbolic extent, which is why
  // `new T[n]` and `malloc(n)` never had this problem.
  if (
    sizeof_measured_type(arguments.front()).is_nil() &&
    !arguments.front().is_constant())
  {
    side_effect_exprt new_array("cpp_new[]");
    new_array.add("#location") = function.cmt_location();
    new_array.size(arguments.front());
    new_array.type() = pointer_typet(unsigned_char_type());
    new_array.type().add("#location") = function.cmt_location();
    do_cpp_new(lhs, new_array, dest);
    return;
  }

  // Change it into a cpp_new expression
  side_effect_exprt new_function("cpp_new");
  new_function.add("#location") = function.cmt_location();
  new_function.add("sizeof") = arguments.front();

  // The allocated element type is the T of a `sizeof(T)` size argument,
  // recovered from the unfolded sizeof node (esbmc/esbmc#5337). When the
  // argument is not a sizeof (e.g. operator new(n) for a raw byte count),
  // fall back to a single unsigned integer spanning the requested bytes.
  typet sizeof_type = sizeof_measured_type(arguments.front());
  if (sizeof_type.is_nil())
  {
    const unsigned char_width = config.ansi_c.char_width;
    BigInt nbytes(1);
    if (arguments.front().is_constant())
      nbytes = binary2integer(arguments.front().value().as_string(), false);
    // Fall back to a single byte for a non-constant or pathological size:
    // 1 byte avoids the crash, and capping the byte count keeps the derived
    // bitvector width from overflowing unsignedbv_typet's 32-bit width.
    if (nbytes < 1 || nbytes > BigInt(0xFFFFFFFFu / char_width))
      nbytes = 1;
    sizeof_type = unsignedbv_typet(nbytes.to_uint64() * char_width);
  }

  // Set return type, a allocated pointer
  // XXX jmorse, const-qual misery
  new_function.type() = pointer_typet(sizeof_type);
  new_function.type().add("#location") = function.cmt_location();

  do_cpp_new(lhs, new_function, dest);
}

/// `__ESBMC_alloca` is the models' spelling: its temp is not a
/// `return_value$_alloca$`/`___builtin_alloca$` name, so its storage never
/// expires (#8691).
static bool is_alloca_function(const std::string &base_name)
{
  return base_name == "alloca" || base_name == "__builtin_alloca" ||
         base_name == "__ESBMC_alloca";
}

static bool is_esbmc_assert(const std::string &base_name)
{
  return base_name == "__ESBMC_assert" || base_name == "__ESBMC_witness_assert";
}

void goto_convertt::do_function_call_symbol(
  const exprt &lhs,
  const exprt &function,
  const exprt::operandst &arguments,
  goto_programt &dest)
{
  if (function.invalid_object())
    return; // ignore

  // lookup symbol
  const irep_idt &identifier = function.identifier();

  const symbolt *symbol = ns.lookup(identifier);
  if (!symbol)
  {
    log_error("Function `{}' not found", id2string(identifier));
    abort();
  }

  if (!is_code_type(migrate_symbol_type(*symbol)))
  {
    log_error(
      "Function `{}' type mismatch: expected code", id2string(identifier));
  }

  // If the symbol is not nil, i.e., the user defined the expected behavior of
  // the builtin function, we should honor the user function and call it.
  // Exception: under --enable-unreachability-intrinsic, reach_error and
  // __VERIFIER_error are treated as error sentinels -- skip any user body and
  // insert ASSERT false at the call site so the violation location in the
  // counterexample/witness points to the call site, not inside the body.
  const bool skip_body =
    options.get_bool_option("enable-unreachability-intrinsic") &&
    (symbol->name == "reach_error" || symbol->name == "__VERIFIER_error");
  if (
    symbol->get_value().is_not_nil() && symbol->get_value().has_operands() &&
    !skip_body)
  {
    // insert function call
    code_function_callt function_call;
    function_call.lhs() = lhs;
    function_call.function() = function;
    function_call.arguments() = arguments;
    function_call.location() = function.location();

    copy(function_call, FUNCTION_CALL, dest);
    return;
  }

  std::string base_name = symbol->name.as_string();

  // __builtin_assume(cond) is GCC/Clang's assumption hint; model it as an
  // assume, like __ESBMC_assume / __VERIFIER_assume. See #4606.
  bool is_assume = (base_name == "__ESBMC_assume") ||
                   (base_name == "__VERIFIER_assume") ||
                   (base_name == "__builtin_assume");
  bool is_assert = (base_name == "assert");

  bool is_loop_invariant = (base_name == "__ESBMC_loop_invariant");
  bool is_requires = (base_name == "__ESBMC_requires");
  bool is_ensures = (base_name == "__ESBMC_ensures");
  bool is_clause = is_requires || is_ensures;
  bool is_assigns = (base_name == "__ESBMC_assigns");

  // Debug: log if we see assigns
  if (is_assigns)
  {
    log_debug(
      "builtin_functions",
      "Found __ESBMC_assigns call with {} arguments",
      arguments.size());
  }

  // A contract clause states nothing outside contract mode. goto_sideeffects
  // already drops it, but only for clauses that arrive as a side-effect
  // expression; the Python frontend emits a direct FUNCTION_CALL, which never
  // reaches that strip, so a live `requires` would be assumed and mask real
  // bugs in the function it annotates.
  if (drop_inactive_contract_clause(is_clause))
    return;

  if (is_assume || is_assert || is_loop_invariant || is_clause)
  {
    if (arguments.size() != 1)
    {
      log_error("`{}' expected to have one argument", id2string(base_name));
      abort();
    }

    if (
      options.get_bool_option("no-assertions") && !is_assume &&
      !is_loop_invariant && !is_clause)
      return;

    // Rafael's invariant merging: combine consecutive
    // __ESBMC_loop_invariant() calls into a single LOOP_INVARIANT
    // instruction for efficiency
    // not tested yet, but should be correct
    goto_programt::targett t;
    expr2tc guard;
    migrate_expr(arguments.front(), guard);

    bool multiple_invariants = false;

    if (is_loop_invariant)
    {
      if (!is_bool_type(guard))
        log_error("invariants must be of bool type");

      goto_programt::instructiont &final_instruct = dest.instructions.back();
      if (final_instruct.is_loop_invariant())
      {
        multiple_invariants = true;
        final_instruct.add_loop_invariant(guard);
      }
      else
      {
        t = dest.add_instruction(LOOP_INVARIANT);
        t->add_loop_invariant(guard);
      }
    }
    else
    {
      // For contract functions, generate ASSUME instructions with special
      // markers
      if (is_clause)
      {
        t = dest.add_instruction(ASSUME);
        t->guard = guard;
      }
      else
      {
        t = dest.add_instruction(is_assume ? ASSUME : ASSERT);
        t->guard = guard;
      }
    }

    // The user may have re-declared the assert or assume functions to take an
    // integer argument, rather than a boolean. This leads to problems at the
    // other end of the model checking process, because we assume that
    // ASSUME/ASSERT insns are boolean exprs.  So, if the given argument to
    // this function isn't a bool, typecast it.  We can't rely on the C/C++
    // type system to ensure that.
    if (!is_loop_invariant && !is_bool_type(t->guard->type))
      t->guard = typecast2tc(get_bool_type(), t->guard);

    // make sure that we don't alraedy have a location
    if (!multiple_invariants)
    {
      t->location = function.location();
      t->location.user_provided(true);
    }

    if (is_assert)
      t->location.property("assertion");

    // Mark contract clauses with special comments
    if (is_requires)
      t->location.comment("contract::requires");
    else if (is_ensures)
      t->location.comment("contract::ensures");

    if (lhs.is_not_nil())
    {
      log_error("{} expected not to have LHS", id2string(base_name));
      abort();
    }
  }
  else if (base_name == "__ESBMC_assigns_impl")
  {
    // __ESBMC_assigns_impl(&expr1, &expr2, ...): unified assigns clause handler
    //
    // The macro __ESBMC_assigns(x) expands to __ESBMC_assigns_impl(&(x))
    // This allows accepting any lvalue expression (scalars, arrays, struct
    // fields, etc.)
    //
    // Strategy: For each argument, unwrap the address_of to get the original
    // expression, then create an ASSIGN to a sideeffect "assigns_target". This
    // stores the expression tree for later evaluation during replace-call with
    // proper parameter substitution.
    //
    if (arguments.empty())
    {
      log_error(
        "`__ESBMC_assigns' expected to have at least one argument (use "
        "__ESBMC_assigns() for empty assigns)");
      abort();
    }

    if (lhs.is_not_nil())
    {
      log_error("__ESBMC_assigns expected not to have LHS");
      abort();
    }

    log_debug(
      "builtin_functions",
      "Processing __ESBMC_assigns with {} arguments",
      arguments.size());

    // Check for empty assigns: __ESBMC_assigns_0() means no side effects.
    // The macro expands to __ESBMC_assigns_impl((void*)0), which arrives here
    // as a single argument: typecast(constant 0, void*). After stripping the
    // typecast we check for a zero constant.
    if (arguments.size() == 1)
    {
      exprt first_arg = arguments[0];
      // Strip typecast if present
      if (first_arg.id() == "typecast" && first_arg.operands().size() == 1)
      {
        first_arg = first_arg.op0();
      }

      // Detect the zero constant produced by the (void*)0 macro expansion
      if (
        first_arg.is_zero() ||
        (first_arg.id() == "constant" && first_arg.get("value") == "0"))
      {
        log_debug(
          "builtin_functions",
          "__ESBMC_assigns(0) - pure function (no side effects)");

        // Generate a special marker to indicate explicit empty assigns
        goto_programt::targett t = dest.add_instruction(ASSERT);
        t->guard = gen_true_expr();
        t->location = function.location();
        t->location.comment("contract::assigns_empty");
        t->location.property("empty assigns marker");

        return;
      }
    }

    // For each argument, unwrap address_of and create an assigns_target
    // sideeffect
    for (size_t i = 0; i < arguments.size(); ++i)
    {
      exprt actual_arg = arguments[i];

      // Strip typecast if present
      if (actual_arg.id() == "typecast" && actual_arg.operands().size() == 1)
      {
        actual_arg = actual_arg.op0();
      }

      // Unwrap the address_of from macro expansion: &(expr) -> expr
      if (actual_arg.id() == "address_of" && actual_arg.operands().size() == 1)
      {
        actual_arg = actual_arg.op0();
        log_debug(
          "builtin_functions",
          "  Unwrapped address_of for assigns target {}: {}",
          i,
          actual_arg.pretty());
      }
      else if (actual_arg.type().is_pointer())
      {
        // Pointer-typed argument: Clang simplified &(*ptr) to ptr.
        // This is expected for __ESBMC_assigns(*ptr) patterns.
        log_debug(
          "builtin_functions",
          "  Pointer-typed assigns target {} (from *ptr pattern): {}",
          i,
          actual_arg.pretty());
      }
      else
      {
        // This shouldn't happen if using the macro correctly
        log_warning(
          "__ESBMC_assigns: unexpected argument form. "
          "Please use __ESBMC_assigns(expr) where expr is an lvalue.");
      }

      log_debug(
        "builtin_functions", "  Assigns target {}: {}", i, actual_arg.pretty());

      actual_arg = assigns_marker_operand(actual_arg);

      // Create a sideeffect expression to mark this as an assigns target
      // Type is inherited from the actual argument (after stripping typecast)
      exprt assigns_expr("sideeffect", actual_arg.type());
      assigns_expr.set("statement", "assigns_target");
      assigns_expr.copy_to_operands(actual_arg);
      assigns_expr.location() = function.location();

      symbolt &tmp_sym = new_tmp_symbol(actual_arg.type());
      symbol_exprt tmp_lhs(tmp_sym.name, actual_arg.type());

      code_assignt assignment(tmp_lhs, assigns_expr);
      assignment.location() = function.location();
      copy(assignment, ASSIGN, dest);
    }
  }
  else if (base_name == "__ESBMC_loop_assigns_impl")
    do_loop_assigns(lhs, function, arguments, dest);
  else if (base_name == "__ESBMC_loop_decreases")
    do_loop_decreases(lhs, function, arguments, dest);
  else if (base_name == "__ESBMC_old_raw")
  {
    // __ESBMC_old_raw(void* addr): low-level implementation of __ESBMC_old().
    // Called via the macro: #define __ESBMC_old(x)
    // (*(__typeof__(x)*)__ESBMC_old_raw(&(x)))
    //
    // The argument is (void*)(&x) — a pointer to the lvalue x.
    // We strip the void* cast and address_of to recover the original expression
    // x, then create an old_snapshot sideeffect with x as operand (type T). The
    // sideeffect is typed as void* (matching the lhs) to avoid type mismatch;
    // the contracts processing uses the operand's type T to create the
    // snapshot.
    if (arguments.size() != 1)
    {
      log_error("`__ESBMC_old_raw' expected to have one argument");
      abort();
    }

    if (lhs.is_nil())
    {
      log_error(
        "`__ESBMC_old_raw' must be used in an expression (requires LHS)");
      abort();
    }

    // Strip all typecasts from the argument: (void*)&x → &x
    exprt addr_arg = arguments[0];
    while (addr_arg.id() == "typecast" && addr_arg.operands().size() == 1)
      addr_arg = addr_arg.op0();

    // Extract the inner expression from address_of: &x → x (type T)
    exprt inner_expr;
    if (addr_arg.id() == "address_of" && addr_arg.operands().size() == 1)
      inner_expr = addr_arg.op0();
    else
      inner_expr = std::move(addr_arg); // Fallback: use addr_arg as-is

    // Create old_snapshot sideeffect with lhs type (void*) to avoid assignment
    // type mismatch. The operand retains the original expression type T so that
    // collect_old_snapshots_from_body can create a correctly-typed snapshot.
    exprt old_expr("sideeffect", lhs.type());
    old_expr.set("statement", "old_snapshot");
    old_expr.copy_to_operands(inner_expr);
    old_expr.location() = function.location();

    code_assignt assignment(lhs, old_expr);
    assignment.location() = function.location();
    copy(assignment, ASSIGN, dest);
  }
  else if (is_esbmc_assert(base_name))
    do_esbmc_assert(lhs, function, arguments, dest, base_name);
  else if (
    base_name == "__VERIFIER_error" || base_name == "reach_error" ||
    base_name == "__builtin_unreachable")
  {
    if (!arguments.empty())
    {
      log_error("`{}' expected to have no arguments", id2string(base_name));
      abort();
    }

    /* <https://gitlab.com/sosy-lab/benchmarking/sv-benchmarks/-/issues/1296> */
    if (
      base_name == "__builtin_unreachable" &&
      config.options.get_bool_option("sv-comp"))
      return;

    if (!options.get_bool_option("no-assertions"))
    {
      goto_programt::targett t = dest.add_instruction(ASSERT);
      t->guard = gen_false_expr();
      t->location = function.location();
      t->location.user_provided(true);
      t->location.property("assertion");
      t->location.comment(base_name);
    }
    else
      // Under --no-assertions, trigger the memory-leak-check walker on this
      // abnormal-termination path (mirrors __assert_fail's handling and what
      // abort() does in the stdlib operational model).
      emit_assert_fail_noreturn(function.location(), dest);

    if (lhs.is_not_nil())
    {
      log_error("`{}' expected not to have LHS", id2string(base_name));
      abort();
    }

    goto_programt::targett a = dest.add_instruction(ASSUME);
    a->guard = gen_false_expr();
    a->location = function.location();
    a->location.user_provided(true);
  }
  else if (base_name == "__builtin_trap")
  {
    if (config.options.get_bool_option("memory-leak-check"))
      emit_assert_fail_noreturn(function.location(), dest);
    else
    {
      goto_programt::targett a = dest.add_instruction(ASSUME);
      a->guard = gen_false_expr();
      a->location = function.location();
      a->location.user_provided(true);
    }
  }
  else if (
    (base_name == "__ESBMC_atomic_begin") ||
    (base_name == "__VERIFIER_atomic_begin"))
  {
    do_atomic_begin(lhs, function, arguments, dest);
  }
  else if (
    (base_name == "__ESBMC_atomic_end") ||
    (base_name == "__VERIFIER_atomic_end"))
  {
    do_atomic_end(lhs, function, arguments, dest);
  }
  else if (
    has_prefix(id2string(base_name), "nondet_") ||
    has_prefix(id2string(base_name), "__VERIFIER_nondet_"))
  {
    // The call goes, with whatever it writes through an argument.
    config.ansi_c.has_hidden_writes |= !arguments.empty();

    // make it a side effect if there is an LHS
    if (lhs.is_nil())
      return;

    exprt rhs = side_effect_expr_nondett(lhs.type());
    rhs.location() = function.location();

    code_assignt assignment(lhs, rhs);
    assignment.location() = function.location();
    copy(assignment, ASSIGN, dest);
  }
  else if (base_name == "exit")
  {
    do_exit(lhs, function, arguments, dest);
  }
  else if (base_name == "malloc")
  {
    do_malloc(lhs, function, arguments, dest);
  }
  else if (base_name == "realloc")
  {
    do_realloc(lhs, function, arguments, dest);
  }
  else if (is_alloca_function(base_name))
  {
    do_alloca(lhs, function, arguments, dest);
  }
  else if (base_name == "free")
  {
    do_free(lhs, function, arguments, dest);
  }
  else if (
    base_name == "printf" || base_name == "fprintf" || base_name == "dprintf" ||
    base_name == "sprintf" || base_name == "snprintf" ||
    base_name == "vfprintf" || base_name == "vprintf" ||
    base_name == "vsprintf" || base_name == "vsnprintf" ||
    base_name == "asprintf" || base_name == "vasprintf")
  {
    do_printf(lhs, function, arguments, dest, base_name);
  }
  else if (base_name == "__assert_rtn" || base_name == "__assert_fail")
  {
    // Both take four arguments, but not in the same order. glibc's
    // __assert_fail is (#e, file, line, __func__); Darwin's __assert_rtn is
    // (__func__, file, line, #e) -- the FreeBSD __assert order handled below.
    // Reading argument 0 for both put the enclosing function's name in every
    // macOS counterexample where the failing expression belongs.
    do_assert_fail(
      function,
      arguments,
      dest,
      base_name,
      4,
      base_name == "__assert_rtn" ? 3 : 0);
  }
  else if (config.ansi_c.target.is_freebsd() && base_name == "__assert")
  {
    /* This is FreeBSD, taking 4 arguments: __func__, __FILE__, __LINE__, #e */
    do_assert_fail(function, arguments, dest, base_name, 4, 3);
  }
  else if (base_name == "_wassert")
  {
    // this is Windows: #e, __FILE__, __LINE__
    do_assert_fail(function, arguments, dest, base_name, 3, 0);
  }
  else if (do_operator_new_delete(base_name, lhs, function, arguments, dest))
    return;
  else if (base_name == "__ESBMC_va_arg")
  {
    // This does two things.
    // 1) Move list pointer to next argument.
    //    Done by gcc_builtin_va_arg_next.
    // 2) Return value of argument.
    //    This is just dereferencing.

    if (arguments.size() != 1)
    {
      log_error("`{}' expected to have one argument", id2string(base_name));
      abort();
    }

    if (lhs.is_not_nil())
    {
      // Carry the va_list lvalue as the operand so symex can flag a va_arg
      // on a va_list that was never initialised by va_start; the argument's
      // value plays no role in resolving the vararg itself.
      side_effect_exprt rhs("va_arg", lhs.type());
      rhs.copy_to_operands(make_va_list(arguments[0]));
      rhs.location() = function.location();
      goto_programt::targett t2 = dest.add_instruction(ASSIGN);
      exprt assign_expr = code_assignt(lhs, rhs);
      migrate_expr(assign_expr, t2->code);
      t2->location = function.location();
    }
  }
  else if (base_name == "__ESBMC_va_copy")
  {
    if (arguments.size() != 2)
    {
      log_error("`{}' expected to have two arguments", id2string(base_name));
      abort();
    }

    exprt dest_expr = make_va_list(arguments[0]);
    exprt src_expr = typecast_exprt(arguments[1], dest_expr.type());

    if (!is_lvalue(dest_expr))
    {
      log_error("va_copy argument expected to be lvalue");
      abort();
    }

    goto_programt::targett t = dest.add_instruction(ASSIGN);
    exprt assign_expr = code_assignt(dest_expr, src_expr);
    migrate_expr(assign_expr, t->code);
    t->location = function.location();
  }
  else if (base_name == "__ESBMC_va_start")
  {
    // Set the list argument to be the address of the
    // parameter argument.
    if (arguments.size() != 2)
    {
      log_error("`{}' expected to have two arguments", id2string(base_name));
      abort();
    }

    exprt dest_expr = make_va_list(arguments[0]);
    exprt src_expr =
      typecast_exprt(address_of_exprt(arguments[1]), dest_expr.type());

    if (!is_lvalue(dest_expr))
    {
      log_error("va_start argument expected to be lvalue");
      abort();
    }

    goto_programt::targett t = dest.add_instruction(ASSIGN);
    exprt assign_expr = code_assignt(dest_expr, src_expr);
    migrate_expr(assign_expr, t->code);
    t->location = function.location();
  }
  else if (base_name == "__ESBMC_va_end")
  {
    // Invalidates the argument. We do so by setting it to NULL.
    if (arguments.size() != 1)
    {
      log_error("`{}' expected to have one argument", id2string(base_name));
      abort();
    }

    exprt dest_expr = make_va_list(arguments[0]);

    if (!is_lvalue(dest_expr))
    {
      log_error("va_end argument expected to be lvalue");
      abort();
    }

    // our __builtin_va_list is a pointer
    if (ns.follow(dest_expr.type()).is_pointer())
    {
      goto_programt::targett t = dest.add_instruction(ASSIGN);
      exprt assign_expr = code_assignt(dest_expr, gen_zero(dest_expr.type()));
      migrate_expr(assign_expr, t->code);
      t->location = function.location();
    }
  }
  else if (base_name == "__builtin_va_start")
  {
    // For Clang fontend, no assignment is needed
    // just check the type
    exprt dest_expr = make_va_list(arguments[0]);

    if (!is_lvalue(dest_expr))
    {
      log_error("va_start argument expected to be lvalue");
      abort();
    }

    emit_va_marker_call(function, arguments, dest);
  }
  else if (base_name == "__builtin_va_end")
  {
    // For Clang fontend, no assignment is needed,
    // goto_symex implements VA
    exprt dest_expr = make_va_list(arguments[0]);

    if (!is_lvalue(dest_expr))
    {
      log_error("va_end argument expected to be lvalue");
      abort();
    }
  }
  else if (base_name == "__builtin_va_copy")
  {
    // For Clang frontend, goto_symex tracks VA args via va_index in the
    // call frame, so va_arg needs no assignment here. Emitting an ASSIGN
    // crashes the pointer analysis on Linux/Windows where va_list is a
    // struct array, so those targets keep the erased form. Where va_list is
    // a plain pointer, emit the real copy. Either way the marker call below
    // tells symex_printf's va_list recovery that the destination now aliases
    // another va_list.
    exprt dest_expr = make_va_list(arguments[0]);

    if (!is_lvalue(dest_expr))
    {
      log_error("va_copy argument expected to be lvalue");
      abort();
    }

    if (arguments.size() >= 2 && ns.follow(dest_expr.type()).is_pointer())
    {
      exprt src_expr =
        typecast_exprt(make_va_list(arguments[1]), dest_expr.type());
      goto_programt::targett t = dest.add_instruction(ASSIGN);
      exprt assign_expr = code_assignt(dest_expr, src_expr);
      migrate_expr(assign_expr, t->code);
      t->location = function.location();
    }

    if (arguments.size() >= 2)
      emit_va_marker_call(function, arguments, dest);
  }
  // Nontemporal means "do not cache please" (https://lwn.net/Articles/255364/)
  else if (base_name == "__builtin_nontemporal_load")
  {
    // T __builtin_nontemporal_load(T *addr);
    if (arguments.size() != 1)
    {
      log_error("`{}' expected to have one argument", id2string(base_name));
      abort();
    }

    goto_programt::targett t_n = dest.add_instruction(ASSIGN);

    exprt deref("dereference", lhs.type());
    deref.copy_to_operands(arguments[0]);

    exprt new_assign = code_assignt(lhs, deref);
    expr2tc new_assign_expr;
    migrate_expr(new_assign, new_assign_expr);
    t_n->code = new_assign_expr;
    t_n->location = function.location();
  }
  else if (
    base_name == "__ESBMC_overflow_result_plus" ||
    base_name == "__ESBMC_overflow_result_minus" ||
    base_name == "__ESBMC_overflow_result_mult" ||
    base_name == "__ESBMC_overflow_result_shl" ||
    base_name == "__ESBMC_overflow_result_unary_minus")
  {
    if (lhs.is_nil())
      return;

    std::string operation;
    std::size_t expected_args = 2;

    if (base_name == "__ESBMC_overflow_result_plus")
      operation = "+";
    else if (base_name == "__ESBMC_overflow_result_minus")
      operation = "-";
    else if (base_name == "__ESBMC_overflow_result_mult")
      operation = "*";
    else if (base_name == "__ESBMC_overflow_result_shl")
      operation = "shl";
    else if (base_name == "__ESBMC_overflow_result_unary_minus")
    {
      operation = "unary-";
      expected_args = 1;
    }

    if (arguments.size() != expected_args)
    {
      log_error("`{}` expects {} argument(s)", base_name, expected_args);
      abort();
    }

    // Prepare the overflow check expression
    exprt overflow_check("overflow-" + operation, bool_typet());
    for (const auto &arg : arguments)
      overflow_check.copy_to_operands(arg);
    overflow_check.location() = function.location();

    // Prepare the actual operation result expression
    exprt result_expr_node(operation, arguments[0].type());
    for (const auto &arg : arguments)
      result_expr_node.copy_to_operands(arg);
    result_expr_node.location() = function.location();

    // Package both in a struct result: { overflow: bool, result: type }
    struct_exprt result_expr;
    result_expr.type() =
      lhs.type(); // assumes lhs type is a struct with two fields
    result_expr.operands().push_back(overflow_check);
    result_expr.operands().push_back(result_expr_node);

    // Final assignment
    code_assignt assignment(lhs, result_expr);
    assignment.location() = function.location();
    copy(assignment, ASSIGN, dest);
    return;
  }
  // Quantifiers passthrough. Converts function calls into forall or exists expr
  else if (base_name == "__ESBMC_forall" || base_name == "__ESBMC_exists")
  {
    if (arguments.size() != 2)
    {
      log_error("`{}' expected to have two arguments", id2string(base_name));
      abort();
    }
    // make it a side effect if there is an LHS
    if (lhs.is_nil())
      return;

    exprt rhs =
      exprt(base_name == "__ESBMC_forall" ? "forall" : "exists", typet("bool"));
    rhs.copy_to_operands(arguments[0]);
    rhs.copy_to_operands(arguments[1]);

    rhs.location() = function.location();

    code_assignt assignment(lhs, rhs);
    assignment.location() = function.location();
    copy(assignment, ASSIGN, dest);
    return;
  }
  else if (base_name == "set_unexpected")
  {
    symbolt new_symbol;
    new_symbol.name = "__ESBMC_unexpected";
    new_symbol.set_type(arguments[0].type());
    new_symbol.id = "c:@F@" + id2string(new_symbol.name);
    new_symbol.set_value(arguments[0].op0().op0());
    new_name(new_symbol);
    return;
  }
  else
  {
    // insert function call
    code_function_callt function_call;
    function_call.lhs() = lhs;
    function_call.function() = function;
    function_call.arguments() = arguments;
    function_call.location() = function.location();

    copy(function_call, FUNCTION_CALL, dest);
  }
}
