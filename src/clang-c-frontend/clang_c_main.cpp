#include <algorithm>
#include <cassert>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/symtab/namespace.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/irep/migrate.h>
#include <clang-c-frontend/clang_c_adjust.h>
#include <clang-c-frontend/clang_c_main.h>

void clang_c_maint::init_variable(codet &dest, const symbolt &sym)
{
  const exprt &value = sym.get_value();

  if (value.is_nil())
    return;

  assert(!value.type().is_code());

  exprt symbol("symbol", sym.get_type());
  symbol.identifier(sym.id);

  code_assignt code(symbol, sym.get_value());
  code.location() = sym.location;

  codet adjusted("decl-block");
  adjust_init(code, adjusted);

  dest.move_to_operands(adjusted.has_operands() ? adjusted : code);
}

void clang_c_maint::adjust_init(code_assignt &, codet &)
{
  // currently nothing to be adjusted for C
}

void clang_c_maint::static_lifetime_init(const contextt &context, codet &dest)
{
  dest = code_blockt();

  // Do assignments based on "value".
  context.foreach_operand_in_order([&dest, this](const symbolt &s) {
    if (s.static_lifetime)
      init_variable(dest, s);
  });

  // call designated "initialization" functions
  context.foreach_operand_in_order([&dest](const symbolt &s) {
    if (s.get_type().initialization() && s.get_type().is_code())
    {
      code_function_callt function_call;
      function_call.function() = symbol_expr(s);
      dest.move_to_operands(function_call);
    }
  });
}

void clang_c_maint::static_lifetime_destroy(codet &)
{
}

static bool mentions_symbol(const irept &irep, const irep_idt &id)
{
  if (irep.id() == "symbol" && irep.identifier() == id)
    return true;
  for (const auto &sub : irep.get_sub())
    if (mentions_symbol(sub, id))
      return true;
  for (const auto &named : irep.get_named_sub())
    if (named.first != "type" && mentions_symbol(named.second, id))
      return true;
  return false;
}

// Only call the atexit handler when some function can register one: its loop
// does not fold under --no-propagation and would unwind without bound. Under
// --memory-leak-check and --termination symex always ran past main, so the
// call stays and their schedule exploration is unchanged.
bool clang_c_maint::atexit_may_register() const
{
  if (
    config.options.get_bool_option("memory-leak-check") ||
    config.options.get_bool_option("termination"))
    return true;

  const irep_idt atexit_id = "c:@F@atexit";
  bool found = false;
  context.foreach_operand([&](const symbolt &s) {
    if (!found && s.id != atexit_id)
      found = mentions_symbol(s.get_value(), atexit_id);
  });
  return found;
}

/// Appends to @p dest a call of each defined function the frontend marked with
/// @p attribute, GCC's "#constructor" or "#destructor" and its priority.
/// Constructors run by ascending priority, then in declaration order;
/// destructors in the reverse of that order, as GCC and Clang emit them.
void clang_c_maint::call_marked_functions(
  codet &dest,
  const irep_idt &attribute) const
{
  std::vector<std::pair<long, const symbolt *>> marked;
  context.foreach_operand_in_order([&](const symbolt &s) {
    const irep_idt &priority = s.get_type().get(attribute);
    if (!priority.empty() && s.get_value().is_not_nil())
      marked.emplace_back(std::stol(id2string(priority)), &s);
  });
  std::stable_sort(
    marked.begin(), marked.end(), [](const auto &a, const auto &b) {
      return a.first < b.first;
    });
  if (attribute == "#destructor")
    std::reverse(marked.begin(), marked.end());

  for (const auto &[priority, s] : marked)
  {
    code_function_callt call;
    call.location() = s->location;
    call.function() = symbol_expr(*s);
    dest.move_to_operands(call);
  }
}

// What exit() does after main returns: the atexit handlers (C11 7.22.4.4p4),
// then any static-storage-duration destructors and GCC destructor functions.
void clang_c_maint::add_exit_code(codet &dest, const locationt &location)
{
  if (atexit_may_register())
  {
    code_function_callt atexit_call;
    atexit_call.location() = location;
    atexit_call.function() = symbol_exprt("c:@F@__ESBMC_atexit_handler");
    dest.move_to_operands(atexit_call);
  }

  // exit() in the C library model calls this too.
  code_blockt destructors;
  static_lifetime_destroy(destructors);
  call_marked_functions(destructors, "#destructor");
  const bool any = destructors.has_operands();

  symbolt *existing = context.find_symbol(static_destructors_id);
  if (existing != nullptr)
    existing->set_value(std::move(destructors));
  else
  {
    symbolt fn;
    fn.id = static_destructors_id;
    fn.name = "__ESBMC_static_destructors";
    fn.location = location;
    fn.set_type(code_type2tc(
      std::vector<type2tc>(),
      get_empty_type(),
      std::vector<irep_idt>(),
      false));
    fn.set_value(std::move(destructors));
    context.move(fn);
  }

  if (any)
  {
    code_function_callt call;
    call.location() = location;
    call.function() = symbol_exprt(static_destructors_id, code_typet());
    dest.move_to_operands(call);
  }
}

/// The value of the command-line option @p name, at least @p min. Boost
/// validates the int at parse time; a bogus low value (e.g. 0) would make
/// `assume(1 <= len <= 0)` reduce the path to vacuous truth.
static int int_option(const char *name, int fallback, int min)
{
  const std::string v = config.options.get_option(name);
  int x = fallback;
  if (!v.empty())
    try
    {
      x = std::stoi(v);
    }
    catch (...)
    {
      x = fallback;
    }
  return std::max(x, min);
}

/// Backs @p array_symbol[0 .. --argv-max-args - 1] with separate nondet
/// strings on the paths where the slot is below @p count_symbol.
///
/// Each string is a static char array whose SIZE is a nondet variable bounded
/// in [1, --argv-max-strlen].  Declaring the array type with a symbolic size
/// and setting dynamic_size on it mirrors exactly how argv' itself is
/// modelled, so the dereference checker treats the string length as an SMT
/// variable chosen by the solver.
static void back_with_strings(
  contextt &context,
  codet &init_code,
  const symbolt &array_symbol,
  const symbolt &count_symbol,
  const std::string &prefix)
{
  const int max_args = int_option("argv-max-args", 5, 0);
  // Soft cap: max_strlen feeds a single SMT range so it scales for free,
  // but max_args drives a build-time loop that materialises 2 symbols
  // and ~5 init statements per iteration — a typo here causes OOM
  // before verification starts.  Warn (don't reject) so legitimate
  // wide-fuzz configurations still work.
  if (max_args > 1024)
    log_warning(
      "--argv-max-args={} is unusually large; this will create {} "
      "static symbols and may slow GOTO construction significantly",
      max_args,
      max_args * 2);
  const int max_strlen = int_option("argv-max-strlen", 256, 1);
  const typet char_t = array_symbol.get_type().subtype().subtype();

  for (int ai = 0; ai < max_args; ++ai)
  {
    // Nondet length for this string (uninitialized static ⟹ nondet in
    // symex).
    std::string lname = prefix + "_len_" + std::to_string(ai);
    symbolt len_sym;
    len_sym.name = irep_idt(lname);
    len_sym.id = irep_idt("c:@" + lname);
    len_sym.set_type(uint_type2());
    len_sym.static_lifetime = true;
    len_sym.lvalue = true;
    symbolt *len_ptr = nullptr;
    context.move(len_sym, len_ptr);

    exprt len = symbol_expr(*len_ptr);

    // Bound the length unconditionally; the backing is always present
    // even when ai >= count (the string simply won't be accessed on those
    // paths).
    exprt ge_one(">=", bool_type());
    ge_one.copy_to_operands(len, from_integer(1, uint_type()));
    init_code.copy_to_operands(code_assumet(ge_one));

    exprt le_max("<=", bool_type());
    le_max.copy_to_operands(len, from_integer(max_strlen, uint_type()));
    init_code.copy_to_operands(code_assumet(le_max));

    // char[len] static symbol — symbolic array size mirrors the array
    // itself.
    std::string sname = prefix + "_str_" + std::to_string(ai);
    symbolt str_sym;
    str_sym.name = irep_idt(sname);
    str_sym.id = irep_idt("c:@" + sname);
    str_sym.set_type(migrate_type(array_typet(char_t, len)));
    str_sym.static_lifetime = true;
    str_sym.lvalue = true;
    symbolt *str_ptr = nullptr;
    context.move(str_sym, str_ptr);

    // Set __ESBMC_alloc_size for the string (same pattern as the array).
    exprt str_ds("dynamic_size", size_type());
    str_ds.copy_to_operands(gen_address_of(symbol_expr(*str_ptr)));
    init_code.copy_to_operands(code_assignt(str_ds, len));

    // Enforce null-termination: str[len-1] == '\0'.  Without this the
    // solver may pick len=1 with str[0]!='\0', then strncpy reads str[1]
    // which is out-of-bounds for a 1-element array.
    exprt len_minus_one("-", uint_type());
    len_minus_one.copy_to_operands(len, from_integer(1, uint_type()));
    index_exprt last_char(symbol_expr(*str_ptr), len_minus_one, char_t);
    exprt null_term("=", bool_type());
    null_term.copy_to_operands(last_char, gen_zero(char_t));
    init_code.copy_to_operands(code_assumet(null_term));

    exprt cond_lt("<", bool_type());
    cond_lt.copy_to_operands(
      from_integer(ai, count_symbol.get_type()), symbol_expr(count_symbol));

    index_exprt slot(
      symbol_expr(array_symbol),
      from_integer(ai, index_type()),
      array_symbol.get_type().subtype());

    index_exprt str_first(
      symbol_expr(*str_ptr), gen_zero(index_type()), char_t);
    exprt addr_str("address_of", array_symbol.get_type().subtype());
    addr_str.copy_to_operands(str_first);

    code_ifthenelset if_assign;
    if_assign.cond() = cond_lt;
    if_assign.then_case() = code_assignt(slot, addr_str);
    init_code.copy_to_operands(if_assign);
  }
}

/// The most strings that argv or envp can hold besides its null terminator:
/// an array of as many pointers as @p count_type can count bytes has to fit.
static exprt max_strings(const typet &count_type)
{
  BigInt max;
  if (count_type.id() == "signedbv")
    max = power(2, atoi(count_type.width().c_str()) - 1) - 1;
  else if (count_type.id() == "unsignedbv")
    max = power(2, atoi(count_type.width().c_str())) - 1;
  else
    assert(false);

  max /= config.ansi_c.pointer_width() / 8;
  return from_integer(max - 1, count_type);
}

/// Makes envp' an array of envp_size' strings and a null terminator.
static void init_environment(contextt &context, codet &init_code)
{
  const namespacet ns(context);
  const symbolt &envp_symbol = *ns.lookup("envp'");
  const symbolt &envp_size_symbol = *ns.lookup("envp_size'");
  const typet &count_type = envp_size_symbol.get_type();

  // The environment may be empty, so envp[0] may be NULL.
  exprt envp_ge(">=", bool_type());
  envp_ge.copy_to_operands(symbol_expr(envp_size_symbol), gen_zero(count_type));

  init_code.copy_to_operands(code_assumet(envp_ge));

  // assume envp_size is at most MAX-1

  exprt envp_le("<=", bool_type());
  envp_le.copy_to_operands(
    symbol_expr(envp_size_symbol), max_strings(count_type));

  init_code.copy_to_operands(code_assumet(envp_le));

  index_exprt envp_index(
    symbol_expr(envp_symbol),
    symbol_expr(envp_size_symbol),
    envp_symbol.get_type().subtype());

  // disable bounds check on that one
  // Logic to perform this ^ moved into goto_check, rather than load
  // irep2 with additional baggage.

  // Assign rather than assume the terminator: envp' has no SSA record
  // before the guarded stores below, and symex gives no phi to a name
  // assigned on only one path, so envp[0] would be backed even when
  // envp_size is 0.
  init_code.copy_to_operands(
    code_assignt(envp_index, gen_zero(envp_symbol.get_type().subtype())));

  exprt envp_count("+", uint_type());
  envp_count.copy_to_operands(
    symbol_expr(envp_size_symbol), from_integer(1, count_type));
  exprt envp_bytes("*", uint_type());
  envp_bytes.copy_to_operands(
    envp_count,
    from_integer(
      config.ansi_c.pointer_width() / config.ansi_c.char_width, uint_type()));
  exprt envp_dynamic_size("dynamic_size", size_type());
  envp_dynamic_size.copy_to_operands(gen_address_of(symbol_expr(envp_symbol)));
  init_code.copy_to_operands(code_assignt(envp_dynamic_size, envp_bytes));

  back_with_strings(
    context, init_code, envp_symbol, envp_size_symbol, "__ESBMC_envp");
}

/// Whether the program uses the variable @p id, which a header may declare.
static bool is_used(const contextt &context, const irep_idt &id)
{
  bool used = false;
  context.foreach_operand([&used, &id](const symbolt &s) {
    used = used || mentions_symbol(s.get_value(), id);
  });
  return used;
}

/// Points an `environ` that the program uses and does not define to envp',
/// which holds the same strings (POSIX.1-2017, 8.1). @p has_envp tells whether
/// main takes envp', so that it is initialized already. --partial-order
/// refuses a shared pointer to envp', and keeps environ unknown.
static void init_environ(contextt &context, codet &init_code, bool has_envp)
{
  if (config.options.get_bool_option("partial-order"))
    return;
  for (const irep_idt id : {"c:@environ", "c:@__environ"})
  {
    symbolt *const environ = context.find_symbol(id);
    if (!environ || !environ->is_extern || !is_used(context, id))
      continue;
    const typet type = environ->get_type();
    if (!type.is_pointer() || !type.subtype().is_pointer())
      continue;

    if (!has_envp)
    {
      declare_envp(context, int_type2(), migrate_type(type.subtype()));
      init_environment(context, init_code);
      has_envp = true;
    }
    const symbolt &envp = *context.find_symbol("envp'");
    exprt first("address_of", type);
    first.copy_to_operands(index_exprt(
      symbol_expr(envp), gen_zero(index_type()), envp.get_type().subtype()));
    init_code.copy_to_operands(code_assignt(symbol_expr(*environ), first));
    environ->is_extern = false;
  }
}

bool clang_c_maint::clang_main()
{
  irep_idt main_symbol;

  std::string main = (!config.main.empty()) ? config.main : "main";

  // find main symbol
  std::list<irep_idt> matches;

  context.foreach_named_symbol_with_base(main, [&](irep_idt id) {
    // if user provided class/contract name
    if (!config.cname.empty() && !config.main.empty())
    {
      // Allow user to provide a range. e.g.
      // --class "A B" --function test
      // --contract "Base Derieve" --function _ESBMC_main
      // yet only the first matched one will get verified
      std::istringstream iss(config.cname);
      std::string tgt_cname;
      bool is_found_sym = false;
      while (iss >> tgt_cname)
      {
        const std::string fmt = "@" + tgt_cname + "@F@" + main;
        if (id.as_string().find(fmt) != std::string::npos)
        {
          is_found_sym = true;
          break;
        }
      }
      if (is_found_sym)
      {
        symbolt *s = context.find_symbol(id);
        if (s != nullptr && is_code_type(migrate_symbol_type(*s)))
          matches.push_back(id);
        return false; // first cname match wins; stop scanning
      }
    }
    else
    {
      // look it up
      symbolt *s = context.find_symbol(id);
      if (s != nullptr && is_code_type(migrate_symbol_type(*s)))
        matches.push_back(id);
    }
    return true; // keep scanning
  });

  if (matches.empty())
  {
    log_error("main symbol `{}' not found", main);
    return true; // give up
  }

  if (matches.size() >= 2)
  {
    log_error("main symbol `{}' is ambiguous", main);
    return true;
  }

  main_symbol = matches.front();

  // look it up
  symbolt *s = context.find_symbol(main_symbol);
  if (s == nullptr)
    return false; // give up, no main

  const symbolt &symbol = *s;

  // check if it has a body
  if (symbol.get_value().is_nil())
    return false; // give up

  codet init_code;

  static_lifetime_init(context, init_code);

  init_code.make_block();
  init_code.end_location(symbol.get_value().end_location());

  // build call to function

  code_function_callt call;
  call.location() = symbol.location;
  call.function() = symbol_expr(symbol);

  const code_typet::argumentst &arguments =
    to_code_type(symbol.get_type()).arguments();

  if (symbol.name == "main")
  {
    if (arguments.empty())
    {
      // ok
    }
    else if (arguments.size() == 2 || arguments.size() == 3)
    {
      namespacet ns(context);

      const symbolt &argc_symbol = *ns.lookup("argc'");
      const symbolt &argv_symbol = *ns.lookup("argv'");

      exprt one = from_integer(1, argc_symbol.get_type());

      exprt add("+", uint_type());
      add.copy_to_operands(symbol_expr(argc_symbol), one); // argc + 1

      exprt mult("*", uint_type());
      exprt char_pointer_size = from_integer(
        config.ansi_c.pointer_width() / config.ansi_c.char_width, uint_type());
      mult.copy_to_operands(
        add, char_pointer_size); // (argc + 1) * sizeof(char *)

      // assume argc is at least one
      exprt ge(">=", bool_type());
      ge.copy_to_operands(symbol_expr(argc_symbol), one);

      init_code.copy_to_operands(code_assumet(ge));

      // assume argc is at most MAX-1
      exprt le("<=", bool_type());
      le.copy_to_operands(
        symbol_expr(argc_symbol), max_strings(argc_symbol.get_type()));

      init_code.copy_to_operands(code_assumet(le));

      // Adjust __ESBMC_alloc_size as argv is handled as dynamic array.
      exprt dynamic_size("dynamic_size", size_type());
      dynamic_size.copy_to_operands(gen_address_of(symbol_expr(argv_symbol)));
      init_code.copy_to_operands(code_assignt(dynamic_size, mult));

      // Model argv per C11 §5.1.2.2.1: assume the null terminator.
      // Non-null entries for argv[0..max_args-1] are guaranteed by the
      // backing assignments below; quantifier-based forall is avoided so
      // that solvers without quantifier support (e.g. Boolector) are not
      // broken.  Slots argv[max_args..argc-1] are left uninitialized
      // rather than NULL: this is a bounded under-approximation, raise
      // --argv-max-args for wider coverage at the cost of a larger SMT
      // formula.
      exprt null = gen_zero(argv_symbol.get_type().subtype());

      // argv[argc] == NULL
      index_exprt argv_argc(
        symbol_expr(argv_symbol),
        symbol_expr(argc_symbol),
        argv_symbol.get_type().subtype());
      exprt term_eq("=", bool_type());
      term_eq.copy_to_operands(argv_argc, null);
      init_code.copy_to_operands(code_assumet(term_eq));

      back_with_strings(
        context, init_code, argv_symbol, argc_symbol, "__ESBMC_argv");

      exprt::operandst &operands = call.arguments();

      if (arguments.size() == 3)
        operands.resize(3);
      else
        operands.resize(2);

      exprt &op0 = operands[0];
      exprt &op1 = operands[1];

      op0 = symbol_expr(argc_symbol);

      const exprt &arg1 = arguments[1];

      index_exprt arg1_index(
        symbol_expr(argv_symbol),
        gen_zero(index_type()),
        arg1.type().subtype());

      // disable bounds check on that one
      // Logic to perform this ^ moved into goto_check, rather than load
      // irep2 with additional baggage.

      op1 = exprt("address_of", arg1.type());
      op1.move_to_operands(arg1_index);

      if (arguments.size() == 3)
      {
        init_environment(context, init_code);

        exprt &op2 = operands[2];
        const exprt &arg2 = arguments[2];

        index_exprt arg2_index(
          symbol_expr(*ns.lookup("envp'")),
          gen_zero(index_type()),
          arg2.type().subtype());

        op2 = exprt("address_of", arg2.type());
        op2.move_to_operands(arg2_index);
      }
    }
    else
      assert(false);
  }
  else
  {
    call.arguments().resize(
      arguments.size(), static_cast<const exprt &>(get_nil_irep()));
  }

  init_environ(
    context, init_code, symbol.name == "main" && arguments.size() == 3);

  // Call to main symbol is now in "call"; construct calls to thread library
  // hooks for main thread start and main thread end.

  code_function_callt thread_start_call;
  thread_start_call.location() = symbol.location;
  thread_start_call.function() =
    symbol_exprt("c:@F@__ESBMC_pthread_start_main_hook");
  code_function_callt thread_end_call;
  thread_end_call.location() = symbol.location;
  thread_end_call.function() =
    symbol_exprt("c:@F@__ESBMC_pthread_end_main_hook");

  init_code.move_to_operands(thread_start_call);
  call_marked_functions(init_code, "#constructor");
  init_code.move_to_operands(call);
  add_exit_code(init_code, symbol.location);
  init_code.move_to_operands(thread_end_call);

  // add "main"
  symbolt new_symbol;

  new_symbol.id = "__ESBMC_main";
  new_symbol.name = "__ESBMC_main";
  new_symbol.set_type(code_type2tc(
    std::vector<type2tc>(), get_empty_type(), std::vector<irep_idt>(), false));
  {
    exprt v = new_symbol.get_value();
    v.swap(init_code);
    new_symbol.set_value(std::move(v));
  }

  if (context.move(new_symbol))
  {
    log_error("main already defined by another language module");
    return true;
  }

  return false;
}
