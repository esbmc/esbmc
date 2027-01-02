#include <ac_config.h>

#include <algorithm>
#include <esbmc/bmc.h>
#include <esbmc/esbmc_parseoptions.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/trace/goto_trace.h>
#include <goto-symex/trace/sarif.h>
#include <util/base/cwe_mapping.h>
#include <solvers/smt/smt_result.h>
#include <solvers/smtlib/smtlib_conv.h>
#include <solvers/solve.h>
#include <cctype>
#include <charconv>
#include <clang-c-frontend/clang_c_language.h>
#include <util/config/config.h>
#include <util/base/filesystem.h>
#include <csignal>
#include <cstdlib>
#ifdef __GLIBC__
#  include <malloc.h>
#endif
#include <limits>
#include <util/base/prefix.h>
#include <util/expr/base_type.h>
#include <util/expr/expr_util.h>
#include <util/irep/migrate.h>
#include <util/expr/type_byte_size.h>
#include <set>
#include <unordered_set>
#include <iostream>
#include <fstream>
#include <goto-programs/add_race_assertions.h>
#include <goto-programs/add_restrict_assertions.h>
#include <goto-programs/goto_atomicity_check.h>
#include <goto-programs/goto_check.h>
#include <goto-programs/lift_call_expressions.h>
#include <goto-programs/goto_convert_class.h>
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/exception_typeid.h>
#include <goto-programs/goto_inline.h>
#include <goto-programs/goto_k_induction.h>
#include <goto-programs/goto_termination.h>
#include <esbmc/ranking_synthesis.h>
#include <esbmc/non_termination.h>
#include <goto-programs/goto_loop_simplify.h>
#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/abstract-interpretation/interval_analysis.h>
#include <goto-programs/abstract-interpretation/gcse.h>
#include <goto-programs/goto_statistics.h>
#include <goto-programs/loop_numbers.h>
#include <goto-programs/goto_binary_reader.h>
#include <goto-programs/read_cbmc_goto_object.h>
#include <goto-programs/write_goto_binary.h>
#include <goto-programs/remove_no_op.h>
#include <c2goto/cprover_library.h>
#ifdef ENABLE_PYTHON_FRONTEND
#  include <python-frontend/python_library.h>
#endif

namespace
{
void link_python_model_bodies([[maybe_unused]] goto_functionst &goto_functions)
{
#ifdef ENABLE_PYTHON_FRONTEND
  link_cpython_library_bodies(goto_functions);
#endif
}
} // namespace
#include <goto-programs/remove_unreachable.h>
#include <goto-programs/remove_exceptions.h>
#include <goto-programs/set_claims.h>
#include <goto-programs/show_claims.h>
#include <goto-programs/loop_unroll.h>
#include <goto-programs/goto_check_uninit_vars.h>
#include <goto-programs/goto_check_unchecked_return.h>
#include <goto-programs/dead_store_analysis.h>
#include <goto-programs/mark_decl_as_non_det.h>
#include <goto-programs/assign_params_as_non_det.h>
#include <goto2c/goto2c.h>
#include <goto2lean/goto2lean.h>
#include <goto2lean/goto2lean_program.h>
#include <util/irep/irep.h>
#include <langapi/languages.h>
#include <langapi/mode.h>
#include <memory>
#include <pointer-analysis/goto_program_dereference.h>
#include <pointer-analysis/show_value_sets.h>
#include <pointer-analysis/value_set_analysis.h>
#include <util/symtab/symbol.h>
#include <util/base/time_stopping.h>
#include <goto-programs/goto_cfg.h>
#include <langapi/language_util.h>
#include <goto-programs/contracts/contracts.h>

#ifndef _WIN32
#  include <sys/wait.h>
#  include <fcntl.h>
#  ifdef __GLIBC__
#    include <execinfo.h>
#  endif
#endif

#ifdef ENABLE_GOTO_CONTRACTOR
#  include <goto-programs/goto_contractor.h>
#endif

bool esbmc_parseoptionst::set_claims(goto_functionst &goto_functions)
{
  try
  {
    if (cmdline.isset("claim"))
      ::set_claims(goto_functions, cmdline.get_values("claim"));
  }

  catch (const char *e)
  {
    log_error("{}", e);
    return true;
  }

  catch (const std::string &e)
  {
    log_error("{}", e);
    return true;
  }

  catch (int)
  {
    return true;
  }

  return false;
}

// This method performs a wide range of actions that can be broadly divided
// into 3 main steps:
//
//  1) creating a GOTO program,
//  2) processing the GOTO program, and
//  3) outputting the GOTO program.
//
// This method is typically used as the second stage
// (right after parsing the command line options) by the verification methods
// (i.e., BMC, k-induction, etc).
//
// \param options - various options used during the above steps,
// \param goto_functions - the "created and processed" GOTO program.
bool esbmc_parseoptionst::get_goto_program(
  optionst &options,
  goto_functionst &goto_functions)
{
  try
  {
    fine_timet create_start = current_time();
    if (create_goto_program(options, goto_functions))
      return true;
    fine_timet create_stop = current_time();
    log_status(
      "GOTO program creation time: {}s",
      time2string(create_stop - create_start));

    if (options.get_bool_option("statistics"))
      print_goto_statistics(collect_goto_statistics(goto_functions));

    if (
      options.get_bool_option("validate-violation-witness") &&
      spawns_threads(goto_functions))
    {
      log_status(
        "Violation witness validation is not supported for concurrent "
        "programs");
      log_fail("VERIFICATION UNKNOWN");
      options.set_option("skip-bmc", true);
      return false;
    }

#ifdef __GLIBC__
    /* Building the GOTO program allocates and frees the whole
     * operational-model library, and with one arena (see main.cpp) those blocks
     * are in the arena everything after this point allocates from. Handing them
     * back here is what keeps encoding from paying for them (esbmc/esbmc#6831).
     */
    malloc_trim(0);
#endif

    if (options.get_bool_option("sv-comp"))
      configure_sv_comp_threads(options, goto_functions);

    fine_timet process_start = current_time();
    if (process_goto_program(options, goto_functions))
      return true;
    fine_timet process_stop = current_time();
    log_status(
      "GOTO program processing time: {}s",
      time2string(process_stop - process_start));
    if (output_goto_program(options, goto_functions))
      return true;
  }

  catch (const char *e)
  {
    log_error("{}", e);
    return true;
  }

  catch (const std::string &e)
  {
    log_error("{}", e);
    return true;
  }

  catch (std::bad_alloc &)
  {
    log_error("Out of memory");
    return true;
  }

  return false;
}

/// SV-COMP runs every task with the same command line, so the configuration
/// for concurrent programs is chosen here, from the program: only one that can
/// start a thread from main gets it. The wrapper used to match pthread_create
/// in the source, which also caught programs that never call it (#10189).
void esbmc_parseoptionst::configure_sv_comp_threads(
  optionst &options,
  const goto_functionst &goto_functions)
{
  // Termination has its own strategy and no schedule bound.
  if (options.get_bool_option("termination") || !spawns_threads(goto_functions))
    return;

  log_status("The program can start a thread: verifying its schedules");

  // Interval analysis and loop unrolling assume one thread.
  for (const char *flag : {"interval-analysis", "goto-unwind"})
    cmdline.vm.erase(flag);
  std::erase_if(goto_preprocess_algorithms, [](const auto &algorithm) {
    return dynamic_cast<const bounded_loop_unroller *>(algorithm.get());
  });

  // The inductive step stops at the first thread, so search for violations
  // with incremental BMC instead. Correctness-witness validation needs
  // k-induction to check the invariants.
  if (!cmdline.isset("validate-correctness-witness"))
  {
    // Conversion has already dropped the assertions the base case would check.
    if (cmdline.isset("forward-condition") && !strategy_requested())
    {
      log_error(
        "--forward-condition cannot be combined with --sv-comp for a program "
        "that starts a thread");
      exit(1);
    }
    cmdline.vm.erase("k-induction");
    options.set_option("k-induction", false);
    options.set_option("incremental-bmc", true);
  }

  // No --context-bound default: a truncated schedule space would still report
  // SUCCESSFUL, so only the falsification rounds below are bounded.
  options.set_option("cswitch-skip-readonly-globals", true);
  // Bounded rounds first can only report a violation (#6831, #6947); they
  // cannot run with --multi-property. A boost default makes cmdline.isset
  // true, so test the option itself (#8220). --partial-order has no schedules
  // to bound.
  if (
    options.get_option("falsify-context-bound").empty() &&
    !options.get_bool_option("multi-property") &&
    !options.get_bool_option("partial-order"))
    options.set_option("falsify-context-bound", "3");

  // --smt-symex-guard makes sibling schedules share a solver context (#6831,
  // #7043). A data-race run keeps a race claim open on every schedule and
  // runs out of memory with it (#9692). --partial-order has no schedules, and
  // the solver symex fills misses the guards its memory model rewrites.
  if (
    !cmdline.isset("data-races-check-only") &&
    !options.get_bool_option("partial-order"))
  {
    options.set_option("smt-symex-guard", true);
    options.set_option("smt-during-symex", true);
  }
  // --parallel-solving jobs would all solve on that one context (#12669).
  if (options.get_bool_option("parallel-solving"))
  {
    log_status("--parallel-solving: not sharing a solver across schedules");
    options.set_option("smt-symex-guard", false);
    options.set_option("smt-during-symex", false);
  }
  // A solver flag still takes precedence over the default.
  if (!cmdline.isset("default-solver") && solver_built_in("bitwuzla"))
    options.set_option("default-solver", "bitwuzla");

  config.options = options;
}

// Retarget the synthesised __ESBMC_main wrapper so its boilerplate call to
// c:@F@main instead dispatches to `target`. Used to bridge the entry point of a
// loaded --binary onto the program's real entry: a CBMC goto-binary's
// __CPROVER__start, or a user-selected --function harness. Without this,
// __ESBMC_main would run the empty boilerplate main and report a verdict over
// essentially no program. `init` is spliced in ahead of the call. No-op if
// __ESBMC_main was not synthesised.
// Returns true when `target` names no function in the program, so the caller
// reports it instead of the inliner aborting on the dangling call.
static bool retarget_esbmc_main(
  goto_functionst &goto_functions,
  const irep_idt &target,
  goto_programt init = {})
{
  auto entry = goto_functions.function_map.find("__ESBMC_main");
  if (entry == goto_functions.function_map.end())
    return false;

  const auto callee = goto_functions.function_map.find(target);
  if (callee == goto_functions.function_map.end())
  {
    log_error(
      "entry point `{}' not found in the goto binary", id2string(target));
    return true;
  }

  Forall_goto_program_instructions (it, entry->second.body)
  {
    if (!it->is_function_call())
      continue;

    code_function_call2t &call = to_code_function_call2t(it->code);
    if (
      is_symbol2t(call.function) &&
      to_symbol2t(call.function).thename == "c:@F@main")
    {
      // A call's function symbol carries the callee's code type; analyses read
      // its parameters from it.
      call.function = symbol2tc(callee->second.type, target);
      // main's argc/argv must not bind the target's parameters, which symex
      // leaves nondet when the call supplies no argument.
      call.operands.clear();
      entry->second.body.destructive_insert(it, init);
    }
  }

  return false;
}

// The assignment CBMC's static_lifetime_init (src/linking/) makes for `sym`, or
// nil when it leaves the symbol unassigned, so nondet.
static exprt cbmc_static_init_value(const symbolt &sym, const namespacet &ns)
{
  static const std::set<std::string> special = {
    "__CPROVER_constant_infinity_uint",
    "__CPROVER_memory",
    "__func__",
    "__FUNCTION__",
    "__PRETTY_FUNCTION__",
    "argc'",
    "argv'",
    "envp'",
    "envp_size'"};
  const std::string &id = sym.id.as_string();
  if (
    !sym.static_lifetime || sym.is_type || sym.is_macro ||
    sym.get_type().is_code() || sym.get_type().is_empty() ||
    special.contains(id) || has_prefix(id, "__CPROVER_architecture_"))
    return nil_exprt();

  if (sym.get_value().is_not_nil())
    return sym.get_value();

  if (sym.is_extern)
    return nil_exprt();

  type2tc type = migrate_symbol_type(sym);
  base_type(type, ns);
  return migrate_expr_back(gen_zero(type, true));
}

static bool is_cbmc_constructor(const symbolt &sym)
{
  if (!sym.get_type().is_code())
    return false;
  const code_typet &type = to_code_type(sym.get_type());
  return type.return_type().id() == "constructor" && type.arguments().empty();
}

// CBMC builds __CPROVER_initialize when it picks the entry point, so a goto
// binary keeps its globals' initial values in the symbol table only.
// __CPROVER__start runs that function; a --function harness skips it, so these
// assignments stand in for it.
static goto_programt cbmc_static_init(
  contextt &context,
  optionst &options,
  const std::unordered_set<irep_idt, irep_id_hash> &preexisting)
{
  const namespacet ns(context);
  code_blockt block;
  std::set<std::string> constructors;
  context.foreach_operand_in_order([&](const symbolt &sym) {
    if (preexisting.contains(sym.id))
      return;
    if (is_cbmc_constructor(sym))
      constructors.insert(sym.id.as_string());
    const exprt value = cbmc_static_init_value(sym, ns);
    if (value.is_nil())
      return;
    code_assignt assign(symbol_expr(sym), value);
    assign.location() = sym.location;
    block.move_to_operands(assign);
  });

  // CBMC then calls each parameterless constructor, in symbol-name order.
  for (const std::string &id : constructors)
  {
    const symbolt &sym = *ns.lookup(id);
    code_function_callt call;
    call.function() = symbol_expr(sym);
    call.location() = sym.location;
    block.move_to_operands(call);
  }

  // A value can carry a side effect -- Kani builds each vtable with a statement
  // expression -- so it is goto-converted, as __CPROVER_initialize is in CBMC.
  goto_programt init;
  goto_convertt(context, options).goto_convert(block, init);
  return init;
}

// Bridge the synthesised __ESBMC_main, which wraps the boilerplate c:@F@main,
// onto the program's real entry. An explicit --function wins; otherwise a CBMC
// binary dispatches into __CPROVER__start (it runs __CPROVER_initialize and
// calls the program's main/harness). Without this, a CBMC binary verifies the
// empty boilerplate main and may report a spurious SUCCESSFUL. Returns true if
// the run cannot continue.
static bool bridge_binary_entry_point(
  const cmdlinet &cmdline,
  contextt &context,
  optionst &options,
  goto_functionst &goto_functions,
  bool cbmc_additions,
  const std::unordered_set<irep_idt, irep_id_hash> &preexisting)
{
  if (cmdline.isset("function"))
  {
    goto_programt init;
    if (cbmc_additions)
      init = cbmc_static_init(context, options, preexisting);
    irep_idt target = cmdline.getval("function");
    if (!cbmc_additions)
    {
      // ESBMC names a C function by its clang USR, a CBMC binary plainly.
      const irep_idt usr = "c:@F@" + id2string(target);
      if (
        !goto_functions.function_map.contains(target) &&
        goto_functions.function_map.contains(usr))
        target = usr;
      if (target == "c:@F@main")
        return false;
    }
    return retarget_esbmc_main(goto_functions, target, init);
  }

  if (
    cbmc_additions && goto_functions.function_map.contains("__CPROVER__start"))
    retarget_esbmc_main(goto_functions, "__CPROVER__start");
  else if (cbmc_additions)
  {
    log_error(
      "CBMC goto-binary has no entry point: no __CPROVER__start and no "
      "--function. Pass --function <harness>.");
    return true;
  }

  return false;
}

// This method creates a GOTO program from the source specified by the
// command line options. A GOTO program can be created:
//
//  1) from a GOTO binary file,
//  2) by parsing the input program files.
//
// \param options - options to be passed through,
// \param goto_functions - this is where the created GOTO program is stored.
static void link_cbmc_libc_bodies(goto_functionst &goto_functions);
static void assign_vla_sizes(
  const contextt &context,
  const std::unordered_set<irep_idt, irep_id_hash> &preexisting,
  goto_functionst &goto_functions);
static void default_kani_allocation(
  bool cbmc_binary,
  const contextt &context,
  optionst &options);
static void
skip_property_classes(const cmdlinet &cmdline, goto_functionst &goto_functions);

bool esbmc_parseoptionst::create_goto_program(
  optionst &options,
  goto_functionst &goto_functions)
{
  try
  {
    // --sol is documented as usable standalone ("also accepted as a
    // positional argument", options.cpp), but its value was never copied
    // into cmdline.args.
    if (cmdline.args.empty() && cmdline.isset("sol"))
      cmdline.args.emplace_back(cmdline.getval("sol"));

    if (cmdline.args.empty())
    {
      log_error("Please provide a program to verify");
      return true;
    }

    // If the user is providing the GOTO functions, we don't need to parse
    if (cmdline.isset("binary"))
    {
      config.ansi_c.has_hidden_writes = true;

      if (cmdline.isset("cprover"))
        log_warning(
          "--cprover is deprecated and has no effect; ESBMC additions are now "
          "linked automatically for CBMC goto-binaries (disable with "
          "--no-cprover-additions)");

      const bool cbmc_binary = has_cbmc_binary_input();
      // CBMC adds no implicit alignment check on dereference: a producer that
      // needs one asserts it in the binary, as Kani does except for its
      // unaligned intrinsics (#10892).
      options.set_option("producer-asserts-alignment", cbmc_binary);
      // CBMC places no object in the first page, so a pointer made from a
      // small integer, as Rust's NonNull::dangling() is, never names one
      // (#10905).
      config.ansi_c.reserve_first_page |= cbmc_binary;

      // A CBMC goto-binary needs ESBMC's additions (the __ESBMC_main entry
      // wrapper and the CPROVER-intrinsic bodies). Synthesise and link them
      // automatically, before reading the binaries so that goto_convert only
      // ever runs over the boilerplate and never clobbers the loaded bodies.
      const bool cbmc_additions =
        cbmc_binary && !cmdline.isset("no-cprover-additions");
      if (cbmc_additions)
      {
        log_status(
          "CBMC goto-binary detected: linking ESBMC additions automatically");
        if (synthesize_cprover_additions(options, goto_functions))
          return true;
      }

      std::unordered_set<irep_idt, irep_id_hash> preexisting;
      context.foreach_operand(
        [&preexisting](const symbolt &s) { preexisting.insert(s.id); });

      if (read_goto_binary(goto_functions))
        return true;

      default_kani_allocation(cbmc_binary, context, options);

      // Resolve CBMC's bodyless libc externals (ceil/floor/..., strlen/strcmp/
      // strncmp) and its library posix_memalign to the operational-model bodies
      // the additions linked, before symex sees a bodyless call returning
      // nondet.
      if (cbmc_additions)
        link_cbmc_libc_bodies(goto_functions);

      if (cbmc_binary)
        assign_vla_sizes(context, preexisting, goto_functions);

      if (
        bridge_binary_entry_point(
          cmdline,
          context,
          options,
          goto_functions,
          cbmc_additions,
          preexisting))
        return true;

      // CBMC serialises some intrinsics (object_size) as expressions that
      // migrate to calls; goto_convert never runs on a loaded binary, so
      // nothing else lifts them out to statement level. After the bridge, so
      // the static initialisers it splices into __ESBMC_main are lifted too.
      lift_call_expressions(context, goto_functions);

      // After the bridge, so the asserts of the spliced initialisers are
      // filtered too.
      skip_property_classes(cmdline, goto_functions);

      goto_functions.update();
    }
    else
    {
      if (parse_goto_program(options, goto_functions))
        return true;
    }
  }

  catch (const char *e)
  {
    log_error("{}", e);
    return true;
  }

  catch (const std::string &e)
  {
    log_error("{}", e);
    return true;
  }

  catch (std::bad_alloc &)
  {
    log_error("Out of memory");
    return true;
  }

  return false;
}

// This method creates a GOTO program from the given GOTO binary.
//
// \param goto_functions - this is where the created GOTO program is stored.
bool esbmc_parseoptionst::read_goto_binary(goto_functionst &goto_functions)
{
  log_progress("Reading GOTO program from file");
  goto_binary_reader goto_reader;
  for (const auto &arg : cmdline.args)
  {
    if (goto_reader.read_goto_binary(arg, context, goto_functions))
    {
      log_error("Failed to read `{}'", arg);
      return true;
    }
  }

  return false;
}

// True if any --binary input is a CBMC goto-binary. CBMC's format starts with
// the magic 0x7f 'G' 'B' 'F'; ESBMC's own format starts with 'G' 'B' 'F'.
bool esbmc_parseoptionst::has_cbmc_binary_input()
{
  for (const auto &arg : cmdline.args)
  {
    std::ifstream in(arg, std::ios::in | std::ios::binary);
    unsigned char hdr[4] = {0, 0, 0, 0};
    // Bounded read: capped at sizeof(hdr) into the fixed-size buffer, and the
    // gcount() check confirms a full header before any byte is inspected
    // (CWE-120/CWE-20).
    in.read(reinterpret_cast<char *>(hdr), sizeof(hdr)); // Flawfinder: ignore
    if (
      in.gcount() >= static_cast<std::streamsize>(sizeof(hdr)) &&
      is_cbmc_goto_magic(hdr))
      return true;
  }
  return false;
}

static constexpr std::string_view kani_prefix = "__KANI_";

// Whether `path` is a CBMC goto-binary whose string table holds `marker`. A
// match only selects a default strategy; a string or identifier that merely
// spells `marker` matches too.
static bool
cbmc_binary_mentions(const std::string &path, std::string_view marker)
{
  std::ifstream in(path, std::ios::in | std::ios::binary);
  unsigned char hdr[4] = {0, 0, 0, 0};
  in.read(reinterpret_cast<char *>(hdr), sizeof(hdr)); // Flawfinder: ignore
  if (
    in.gcount() < static_cast<std::streamsize>(sizeof(hdr)) ||
    !is_cbmc_goto_magic(hdr))
    return false;
  std::string window;
  char buf[1 << 16];
  while (in.read(buf, sizeof(buf)) || in.gcount() > 0) // Flawfinder: ignore
  {
    window.append(buf, in.gcount());
    if (window.contains(marker))
      return true;
    // Keep a tail so a marker split across two reads is still found.
    window.erase(0, window.size() - std::min(window.size(), marker.size() - 1));
  }
  return false;
}

// Kani runs CBMC with --no-malloc-may-fail (kani#891), under which neither
// malloc nor realloc returns NULL; a constant size above the object-size limit
// still yields NULL (memory_alloc.cpp). Unlike has_kani_binary_input, a string
// does not match: a symbol must carry the __KANI_ name, and identifiers
// starting with two underscores are reserved (C11 7.1.3).
static void default_kani_allocation(
  bool cbmc_binary,
  const contextt &context,
  optionst &options)
{
  if (!cbmc_binary)
    return;
  bool kani = false;
  context.foreach_operand(
    [&kani](const symbolt &s) { kani |= has_prefix(s.name, kani_prefix); });
  if (!kani)
    return;
  log_status("Kani goto-binary: assuming malloc and realloc do not fail");
  options.set_option("force-malloc-success", true);
  options.set_option("force-realloc-success", true);
}

static bool
any_binary_mentions(const cmdlinet &cmdline, std::string_view marker)
{
  return cmdline.isset("binary") &&
         std::any_of(
           cmdline.args.begin(), cmdline.args.end(), [marker](const auto &p) {
             return cbmc_binary_mentions(p, marker);
           });
}

// Kani names its helper symbols __KANI_ (e.g. __KANI_is_nonzero_power_of_two).
bool esbmc_parseoptionst::has_kani_binary_input()
{
  return any_binary_mentions(cmdline, kani_prefix);
}

// The CBMC adapter reads a loop contract from this back-edge attribute.
bool esbmc_parseoptionst::has_loop_invariant_binary_input()
{
  return any_binary_mentions(cmdline, "#spec_loop_invariant");
}

// CBMC tags each ASSERT with a property class in its location. Kani's
// reachability_check and cover assertions are informational: CBMC reports them
// as failures and Kani's driver discounts them, so skipping them is opt-in.
static void
skip_property_classes(const cmdlinet &cmdline, goto_functionst &goto_functions)
{
  if (!cmdline.isset("ignore-property-class"))
    return;
  const std::list<std::string> &classes =
    cmdline.get_values("ignore-property-class");
  std::set<irep_idt> ignored(classes.begin(), classes.end());
  // An ASSERT without a class reads back as the empty id; never match it.
  ignored.erase(irep_idt());
  for (auto &[name, function] : goto_functions.function_map)
    for (auto &instruction : function.body.instructions)
      if (
        instruction.is_assert() &&
        ignored.contains(instruction.location.get("property_class")))
        instruction.make_skip();
}

// Bridge CBMC's plain-named bodyless libc externals (e.g. `ceil`, `strlen`) to
// the operational-model bodies the additions link under the C-frontend-mangled
// id (`c:@F@ceil`). CBMC emits libm (ceil/floor/trunc/round, float/long-double
// variants) and string.h (strlen/strcmp/strncmp/strcpy/strncpy/strcat/strncat/
// strchr) functions as bodyless FUNCTION_CALL externals; unlike sqrt/fabs --
// rewritten to expressions in cbmc_adapter -- they have no ESBMC expression
// form and must run the library body. Copying the bodied function's body and
// type onto the bodyless
// declaration lets symex resolve the call: argument_assignments binds actual
// args using the copied type's parameter names, which match the copied body
// (goto-symex/engine/symex_function.cpp). The string bodies, and calloc's zero
// fill, are byte loops, so a call with a symbolic length needs an `--unwind`
// bound like any other loop. posix_memalign is bridged even when it has CBMC's
// library body (see below).
static void link_cbmc_libc_bodies(goto_functionst &goto_functions)
{
  static const char *const libc[] = {
    "ceilf",         "ceil",          "ceill",          "floorf",
    "floor",         "floorl",        "truncf",         "trunc",
    "truncl",        "roundf",        "round",          "roundl",
    "copysignf",     "copysign",      "copysignl",      "fminf",
    "fmin",          "fminl",         "fmaxf",          "fmax",
    "fmaxl",         "fdimf",         "fdim",           "fdiml",
    "modff",         "modf",          "modfl",          "rintf",
    "rint",          "rintl",         "strlen",         "strcmp",
    "strncmp",       "strcpy",        "strncpy",        "strcat",
    "strncat",       "strchr",        "strrchr",        "__fpclassifyf",
    "__fpclassifyd", "__fpclassifyl", "isalnum",        "isalpha",
    "isblank",       "iscntrl",       "isdigit",        "isgraph",
    "islower",       "isprint",       "fesetround",     "fegetround",
    "ispunct",       "isspace",       "isupper",        "isxdigit",
    "tolower",       "toupper",       "atoi",           "atol",
    "strtol",        "calloc",        "posix_memalign", "aligned_alloc"};

  // CBMC's library posix_memalign (goto-instrument --add-library, which Kani
  // runs) calls malloc and constrains no alignment; ESBMC's model does
  // (#11427). CBMC's library has no aligned_alloc.
  const auto replaces_cbmc_body =
    [](const std::string &name, const goto_functiont &fn) {
      return name == "posix_memalign" && !fn.body.instructions.empty() &&
             has_prefix(
               fn.body.instructions.front().location.get_file().as_string(),
               "<builtin-library-");
    };

  const auto link = [&](const std::string &name, const std::string &model) {
    auto bodyless = goto_functions.function_map.find(name);
    if (
      bodyless == goto_functions.function_map.end() ||
      (bodyless->second.body_available &&
       !replaces_cbmc_body(name, bodyless->second)))
      return;

    auto bodied = goto_functions.function_map.find("c:@F@" + model);
    if (
      bodied == goto_functions.function_map.end() ||
      !bodied->second.body_available)
      return;

    bodyless->second.body = bodied->second.body; // operator= fixes up targets
    bodyless->second.type = bodied->second.type;
    bodyless->second.body_available = true;
  };

  for (const char *name : libc)
    link(name, name);

  // What glibc and macOS expand errno to. The binary may come from either, and
  // the additions only know the host's.
  for (const char *name : {"__errno_location", "__error"})
    link(name, "__cbmc_errno_impl");
}

// The byte size of a VLA of type `type`, as generate_dynamic_size_vla computes
// it, or nil when no dimension is variable or one is infinite.
static expr2tc vla_byte_size(const type2tc &type, const namespacet &ns)
{
  const type2tc size_t2 = size_type2();
  expr2tc bytes = constant_int2tc(size_t2, BigInt(1));
  bool variable = false;
  type2tc elem = type;
  while (is_array_type(elem))
  {
    const array_type2t &arr = to_array_type(elem);
    if (arr.size_is_infinite)
      return expr2tc();
    variable |= !is_constant_int2t(arr.array_size);
    bytes = mul2tc(size_t2, bytes, typecast2tc(size_t2, arr.array_size));
    elem = arr.subtype;
  }
  if (!variable)
    return expr2tc();
  return mul2tc(
    size_t2, bytes, constant_int2tc(size_t2, type_byte_size(elem, &ns)));
}

// A CBMC goto-binary declares a VLA by its type alone. The bounds check on a
// pointer into it reads DYNAMIC_SIZE, which generate_dynamic_size_vla assigns
// on the native path and nothing assigns here (#11426). The additions in
// `preexisting` went through goto_convert and are sized already.
static void assign_vla_sizes(
  const contextt &context,
  const std::unordered_set<irep_idt, irep_id_hash> &preexisting,
  goto_functionst &goto_functions)
{
  const namespacet ns(context);
  for (auto &[name, fn] : goto_functions.function_map)
  {
    if (preexisting.contains(name))
      continue;
    Forall_goto_program_instructions (it, fn.body)
    {
      if (!it->is_decl())
        continue;
      const code_decl2t &decl = to_code_decl2t(it->code);
      const expr2tc bytes = vla_byte_size(decl.type, ns);
      if (is_nil_expr(bytes))
        continue;

      expr2tc var = symbol2tc(decl.type, decl.value);
      goto_programt::targett assign = fn.body.insert(std::next(it));
      assign->type = ASSIGN;
      assign->code =
        code_assign2tc(dynamic_size2tc(address_of2tc(decl.type, var)), bytes);
      assign->location = it->location;
      assign->function = it->function;
      it = assign;
    }
  }
}

// Compile a boilerplate translation unit through the normal C-frontend pipeline
// to obtain ESBMC's "additions": typecheck() pulls in the C library via
// add_cprover_library, final() builds the __ESBMC_main entry wrapper, and
// goto_convert() turns them into goto bodies. This is exactly the prebuilt
// library.goto that one otherwise links manually. We run it before reading the
// CBMC binary so goto_convert only ever sees the boilerplate's symbols.
bool esbmc_parseoptionst::synthesize_cprover_additions(
  optionst &options,
  goto_functionst &goto_functions)
{
  file_operations::tmp_file tf =
    file_operations::create_tmp_file("esbmc-cprover-%%%%-%%%%-%%%%.c");
  // Taking the addresses of the bodied libc functions marks them referenced, so
  // add_cprover_library links their operational-model bodies into the
  // additions; link_cbmc_libc_bodies then bridges the CBMC binary's plain-named
  // bodyless declarations to them. Unlike sqrt/fabs (operators rewritten in
  // cbmc_adapter) these have no ESBMC expression form and must run the C
  // library body -- that includes the string.h query functions
  // (strlen/strcmp/strncmp), whose bodies are byte loops. Referencing
  // memcpy/memmove/memset/memcmp additionally force-links string.c, whose
  // bodies pull in
  // __memcpy_impl/__memmove_impl/__memset_impl/__memcmp_impl -- the byte-loop
  // fallbacks intrinsic_memcpy/memmove/memset/memcmp bump to when a size or
  // pointer is symbolic (and, for memmove, when the regions overlap). The
  // cbmc_adapter retargets CBMC's memcpy/memset/memmove/memcmp calls straight
  // to the c:@F@__ESBMC_* intrinsics, but those intrinsics still need the
  // *_impl bodies present for the bump path, so the boilerplate must link them
  // here. The <ctype.h> classifiers/case-mappers (isdigit/toupper/...) are the
  // same bodyless-external shape; their ctype.c bodies are straight-line (no
  // unwind). The <stdlib.h> string-to-integer parsers atoi/atol/strtol likewise
  // bridge to stdlib.c bodies -- these are byte loops, so they need `--unwind`
  // like the string.h family. CBMC 6.8.0 models atoi/atol/strtol but not
  // atoll/strtoll, which stay bodyless (their nondet return already matches
  // CBMC's verdict).
  static const char boilerplate[] =
    "/* Auto-generated: bundle all ESBMC additions for CBMC gotos. */\n"
    "#include <math.h>\n"
    "#include <string.h>\n"
    "#include <ctype.h>\n"
    "#include <stdlib.h>\n"
    "#include <fenv.h>\n"
    "#include <errno.h>\n"
    // CBMC's <math.h> lowers fpclassify(x) to __fpclassify{f,d,l}(x). Only
    // __fpclassifyd is new here -- glibc's <math.h> already declares
    // __fpclassifyf/__fpclassifyl (and macOS's declares all three), but none of
    // that is guaranteed across libcs/feature-test macros, so declare all three
    // explicitly to take their addresses (bodies live in libm/fpclassify.c).
    // CBMC re-links __CPROVER_enforce_requires_is_fresh from its contracts
    // library at analysis time and does not serialise a body, so the adapter
    // retargets the call here. Deliberately not named __ESBMC_*: symex sends
    // every c:@F@__ESBMC* callee to run_intrinsic, which abort()s on a name it
    // does not know.
    // The check-side counterpart. It must never allocate: these two variants
    // ask whether the pointer *already* denotes an object that big, and
    // satisfying them by allocating would mask the violation they exist to
    // catch. Mirrors what CBMC's own check accepts -- a static object passes,
    // a null one does not, and the extent is enforced.
    // Takes the pointer *by value*: unlike the assume-side variants, which get
    // &p so they can write a fresh object back through it, CBMC hands the
    // check-side ones the pointer itself.
    // Declared here rather than in the shared intrinsics preamble: a
    // prototype visible to *every* translation unit makes each native
    // __builtin_object_size call convert its argument to const void *, so the
    // address-of a member arrives as a typecast and the object's own type is
    // lost (regression/extensions/builtin_object_size8). Only this boilerplate
    // calls it by name; the migrated CBMC irep gets its symbol from
    // lift_call_expressions().
    "__SIZE_TYPE__ __ESBMC_builtin_object_size(const void *, int);\n"
    "void __ESBMC_havoc_object_unchecked(void *);\n"
    "void __ESBMC_havoc_target(void *);\n"
    "_Bool __cbmc_is_fresh_check_impl(void *q, __SIZE_TYPE__ n)\n"
    "{\n"
    "  if (q == 0)\n"
    "    return 0;\n"
    "  return __ESBMC_builtin_object_size(q, 0) >= n;\n"
    "}\n"
    "_Bool __cbmc_is_fresh_impl(void **p, __SIZE_TYPE__ n)\n"
    "{\n"
    "  void *q = malloc(n);\n"
    "  __ESBMC_assume(q != 0);\n"
    "  *p = q;\n"
    "  return 1;\n"
    "}\n"
    // The target of cbmc_adapter's `allocate`, which CBMC never lets fail. A
    // request above PTRDIFF_MAX still yields NULL, as under
    // --force-malloc-success, rather than an assumption that prunes the path.
    "void *__cbmc_allocate_impl(__SIZE_TYPE__ n, _Bool zero)\n"
    "{\n"
    "  void *q = zero ? calloc(1, n) : malloc(n);\n"
    "  __ESBMC_assume(q != 0 || n > __PTRDIFF_MAX__);\n"
    "  return q;\n"
    "}\n"
    // CBMC's __CPROVER_array_replace copies the shorter of the two objects'
    // remainders and keeps the destination's tail; __CPROVER_array_copy
    // additionally leaves that tail unconstrained (copied from an
    // uninitialised buffer, without a loop the k-induction and TS-check
    // passes would have to handle). The copy reads the whole source before
    // writing, hence memmove.
    "void __cbmc_array_replace_impl(void *d, const void *s)\n"
    "{\n"
    "  __SIZE_TYPE__ dn = __ESBMC_builtin_object_size(d, 0);\n"
    "  __SIZE_TYPE__ sn = __ESBMC_builtin_object_size(s, 0);\n"
    "  memmove(d, s, sn < dn ? sn : dn);\n"
    "}\n"
    "void __cbmc_array_copy_impl(void *d, const void *s)\n"
    "{\n"
    "  __SIZE_TYPE__ dn = __ESBMC_builtin_object_size(d, 0);\n"
    "  __SIZE_TYPE__ sn = __ESBMC_builtin_object_size(s, 0);\n"
    "  __cbmc_array_replace_impl(d, s);\n"
    "  if (dn > sn)\n"
    "  {\n"
    "    unsigned char tail[dn - sn];\n"
    "    memcpy((unsigned char *)d + sn, tail, dn - sn);\n"
    "  }\n"
    "}\n"
    // cbmc_adapter's byte fill for __CPROVER_array_set through a pointer.
    "void __cbmc_array_set_impl(void *d, unsigned char v)\n"
    "{\n"
    "  memset(d, v, __ESBMC_builtin_object_size(d, 0));\n"
    "}\n"
    "int *__cbmc_errno_impl(void)\n"
    "{\n"
    "  return &errno;\n"
    "}\n"
    "extern int __fpclassifyf(float);\n"
    "extern int __fpclassifyd(double);\n"
    "extern int __fpclassifyl(long double);\n"
    "void *const __esbmc_cbmc_libc_refs[] = {\n"
    "  (void *)ceilf,     (void *)ceil,     (void *)ceill,\n"
    "  (void *)floorf,    (void *)floor,    (void *)floorl,\n"
    "  (void *)truncf,    (void *)trunc,    (void *)truncl,\n"
    "  (void *)roundf,    (void *)round,    (void *)roundl,\n"
    "  (void *)copysignf, (void *)copysign, (void *)copysignl,\n"
    "  (void *)fminf,     (void *)fmin,     (void *)fminl,\n"
    "  (void *)fmaxf,     (void *)fmax,     (void *)fmaxl,\n"
    "  (void *)fdimf,     (void *)fdim,     (void *)fdiml,\n"
    "  (void *)modff,     (void *)modf,     (void *)modfl,\n"
    "  (void *)rintf,     (void *)rint,     (void *)rintl,\n"
    "  (void *)memcpy,    (void *)memmove,  (void *)memset,\n"
    "  (void *)memcmp,\n"
    "  (void *)strlen,    (void *)strcmp,   (void *)strncmp,\n"
    "  (void *)strcpy,    (void *)strncpy,  (void *)strcat,\n"
    "  (void *)strncat,   (void *)strchr,   (void *)strrchr,\n"
    "  (void *)__fpclassifyf, (void *)__fpclassifyd, (void *)__fpclassifyl,\n"
    "  (void *)isalnum,   (void *)isalpha,  (void *)isblank,\n"
    "  (void *)iscntrl,   (void *)isdigit,  (void *)isgraph,\n"
    "  (void *)islower,   (void *)isprint,  (void *)ispunct,\n"
    "  (void *)isspace,   (void *)isupper,  (void *)isxdigit,\n"
    "  (void *)tolower,   (void *)toupper,\n"
    "  (void *)atoi,      (void *)atol,     (void *)strtol,\n"
    "  (void *)calloc,    (void *)__cbmc_allocate_impl,\n"
    "  (void *)posix_memalign, (void *)aligned_alloc,\n"
    "  (void *)__cbmc_is_fresh_impl, (void *)__cbmc_is_fresh_check_impl,\n"
    "  (void *)__cbmc_array_copy_impl, (void *)__cbmc_array_replace_impl,\n"
    "  (void *)__cbmc_array_set_impl,\n"
    // cbmc_adapter's havoc_object target, which symex runs as an intrinsic
    // but goto_inline needs listed as a function.
    "  (void *)__ESBMC_havoc_object_unchecked,\n"
    "  (void *)__ESBMC_havoc_target,\n"
    "  (void *)fesetround, (void *)fegetround,\n"
    "  (void *)__cbmc_errno_impl,\n"
    "};\n"
    "int main(void) { return 0; }\n";
  if (fputs(boilerplate, tf.file()) == EOF || fflush(tf.file()) != 0)
  {
    log_error("could not write boilerplate for CPROVER additions");
    return true;
  }

  // Point the command line at the boilerplate for this one compile, then
  // restore it for the subsequent binary read. The user's --function names a
  // harness in the CBMC binary, not in this boilerplate, so also neutralise
  // config.main (which config.cpp sets from --function) for the compile --
  // otherwise the boilerplate's entry-point synthesis (clang_c_main) looks for
  // that harness here and aborts with "main symbol not found". The retarget in
  // create_goto_program applies --function to the loaded binary afterwards.
  cmdlinet::argst saved_args = cmdline.args;
  const std::string saved_main = config.main;
  cmdline.args = {tf.path()};
  config.main = "";
  bool failed = parse_goto_program(options, goto_functions);
  cmdline.args = saved_args;
  config.main = saved_main;

  if (failed)
    log_error("failed to synthesize ESBMC additions for CBMC goto-binary");
  return failed;
}

/* A call to a bodyless function is reported ("no body for function", see
 * symex_function.cpp), but an undefined external variable was silently havoc'd,
 * leaving no trace that the run covered less than the user believed
 * (esbmc/esbmc#1424). c_link clears is_extern once a definition is linked in,
 * so what survives final() is exactly the undefined set. */
static void warn_undefined_external_symbols(const contextt &context)
{
  std::vector<const symbolt *> undefined;
  context.foreach_operand([&undefined](const symbolt &s) {
    if (s.is_extern && !s.is_type && !is_code_type(migrate_symbol_type(s)))
      undefined.push_back(&s);
  });

  std::sort(
    undefined.begin(), undefined.end(), [](const symbolt *a, const symbolt *b) {
      return a->id < b->id;
    });

  for (const symbolt *s : undefined)
    log_warning(
      "no definition for external symbol {} declared at {}",
      s->name,
      s->location);
}

// Expand --no-standard-checks into the individual checks it stands for. Must
// run before goto_convert, because VLA size checks are generated during goto
// conversion.
static void
expand_no_standard_checks(const cmdlinet &cmdline, optionst &options)
{
  if (
    !cmdline.isset("no-standard-checks") &&
    !options.get_bool_option("no-standard-checks"))
    return;

  options.set_option("no-pointer-check", true);
  options.set_option("no-div-by-zero-check", true);
  options.set_option("no-pointer-relation-check", true);
  options.set_option("no-unlimited-scanf-check", true);
  options.set_option("no-vla-size-check", true);
  options.set_option("no-align-check", true);
  options.set_option("no-bounds-check", true);
}

// --python-check-exceptions reports only the listed exception types and their
// subtypes. A Python assert raises AssertionError, so when no listed type
// covers it, the asserts become assumptions as under
// --python-ignore-assertions. Run before goto_convert, which decides whether an
// assert is emitted.
static void
expand_python_check_exceptions(const contextt &context, optionst &options)
{
  const std::vector<irep_idt> checked = python_checked_exceptions(options);
  if (checked.empty())
    return;
  const exception_typeidt types{namespacet(context)};
  for (const irep_idt &name : checked)
    if (!types.is_registered(name))
      throw "--python-check-exceptions: no type named " + name.as_string();
  if (!checks_exception(types, "AssertionError", checked))
    options.set_option("python-ignore-assertions", true);
}

static void output_parse_tree(
  const cmdlinet &cmdline,
  const language_uit::langmapt &languages)
{
  if (cmdline.isset("parse-only"))
    exit(0);
  if (!cmdline.isset("parse-tree-only") && !cmdline.isset("parse-tree-too"))
    return;

  std::ostringstream oss;
  for (const auto &it : languages)
    it.second->show_parse(oss);
  log_status("{}", oss.str());
  if (cmdline.isset("parse-tree-only"))
    exit(0);
}

// This method creates a GOTO program by parsing the input program files.
//
// \param options - options to be passed to the program parser,
// \param goto_functions - this is where the created GOTO program is stored.
bool esbmc_parseoptionst::parse_goto_program(
  optionst &options,
  goto_functionst &goto_functions)
{
  try
  {
    if (parse(cmdline))
      return true;

    output_parse_tree(cmdline, langmap);

    // Typechecking (old frontend) or adjust (clang frontend)
    if (typecheck())
      return true;
    if (final())
      return true;

    warn_undefined_external_symbols(context);

    // we no longer need any parse trees or language files
    clear_parse();

    if (cmdline.isset("symbol-table-too") || cmdline.isset("symbol-table-only"))
    {
      std::ostringstream oss;
      show_symbol_table_plain(oss);
      log_status("{}", oss.str());
      if (cmdline.isset("symbol-table-only"))
        exit(0);
    }

    expand_no_standard_checks(cmdline, options);
    expand_python_check_exceptions(context, options);

    log_progress("Generating GOTO Program");
    goto_convert(context, options, goto_functions);
    link_python_model_bodies(goto_functions);
    assert_no_pruned_calls(goto_functions);
  }

  catch (const char *e)
  {
    log_error("{}", e);
    return true;
  }

  catch (const std::string &e)
  {
    log_error("{}", e);
    return true;
  }

  catch (std::bad_alloc &)
  {
    log_error("Out of memory");
    return true;
  }

  // Frontends report unconvertible input by throwing (e.g. the Python
  // converter's unresolvable-attribute paths). Without this the exception
  // escapes to std::terminate and the process dies on SIGABRT -- the failure
  // mode that replacing abort() with a throw was meant to remove.
  catch (const std::exception &e)
  {
    log_error("{}", e.what());
    return true;
  }

  return false;
}

// With --goto2lean, writes the Lean translation and exits.
static void translate_to_lean_if_requested(
  const cmdlinet &cmdline,
  const optionst &options,
  const namespacet &ns,
  const goto_functionst &goto_functions)
{
  if (!cmdline.isset("goto2lean"))
    return;
  const std::string entry = cmdline.isset("function")
                              ? cmdline.getval("function")
                              : std::string("main");
  // driver.cpp removed any earlier --output file before the front end ran.
  const std::string &filename = options.get_option("output");
  std::string res;
  try
  {
    // Checked during symbolic execution, so not in the GOTO program.
    for (const char *limit : {"stack-limit", "total-stack-limit"})
      if (atol(options.get_option(limit).c_str()) > 0)
        throw goto2lean_unsupported(
          "goto2lean: unsupported --" + std::string(limit));
    const bool int_mode = options.get_bool_option("int-encoding");
    res =
      cmdline.isset("goto2lean-program")
        ? goto2lean_programt(ns, goto_functions, entry, int_mode).translate()
        : goto2leant(
            ns,
            goto_functions,
            entry,
            int_mode,
            !options.get_bool_option("no-div-by-zero-check"))
            .translate();
  }
  catch (const goto2lean_unsupported &e)
  {
    log_error("{}", e.what());
    std::exit(1);
  }
  if (!filename.empty())
  {
    std::ofstream out(filename);
    out << res;
    if (!out)
    {
      log_error("goto2lean: cannot write {}", filename);
      std::exit(1);
    }
  }
  else
    std::cout << res;
  std::exit(0); // its own status: failures exit 1, front-end errors 6
}

// This method provides different output methods for the given GOTO program.
// Depending on the provided options this method can:
//
//  - output the given GOTO program as text,
//  - translate the provided GOTO program into C,
//  - create a GOTO binary from this GOTO program,
//  - methods outputting some additional information of the GOTO program.
//
// \param options - various options setting the output methods,
// \param goto_functions - the GOTO program to be output.
bool esbmc_parseoptionst::output_goto_program(
  optionst &options,
  goto_functionst &goto_functions)
{
  try
  {
    namespacet ns(context);

    // show it?
    if (cmdline.isset("show-loops"))
    {
      show_loop_numbers(goto_functions);
      get_goto_program_status = 0;
      return true;
    }

    // show it?
    if (cmdline.isset("show-goto-value-sets"))
    {
      value_set_analysist value_set_analysis(ns);
      value_set_analysis(goto_functions);
      std::ostringstream oss;
      show_value_sets(goto_functions, value_set_analysis, oss);
      log_result("{}", oss.str());
      get_goto_program_status = 0;
      return true;
    }

    // Write the GOTO program into a binary
    if (cmdline.isset("output-goto"))
    {
      log_status("Writing GOTO program to file");
      std::ofstream oss(
        cmdline.getval("output-goto"), std::ios::out | std::ios::binary);
      if (write_goto_binary(oss, context, goto_functions))
      {
        log_error("Failed to generate goto binary file"); // TODO: explain why
        abort();
      };
      get_goto_program_status = 0;
      return true;
    }

    if (cmdline.isset("show-ileave-points"))
    {
      print_ileave_points(ns, goto_functions);
      get_goto_program_status = 0;
      return true;
    }

    // Output the GOTO program to the log (and terminate or continue) in
    // a human-readable format
    if (
      cmdline.isset("goto-functions-too") ||
      cmdline.isset("goto-functions-only"))
    {
      std::ostringstream oss;
      goto_functions.output(ns, oss);
      log_status("{}", oss.str());
      if (cmdline.isset("goto-functions-only"))
        exit(0);
    }

    if (cmdline.isset("dump-goto-cfg"))
    {
      goto_cfg cfg(goto_functions);
      cfg.dump_graph();
      get_goto_program_status = 0;
      return true;
    }

    // Print a flat list of every function call site with its arguments.
    // Output format: caller -> callee(arg1, arg2, ...) [file:line]
    // Nested calls appear as separate lines with compiler-generated
    // temporaries (e.g. return_value$_add$5) showing data flow.
    if (cmdline.isset("show-call-sites"))
    {
      for (const auto &f : goto_functions.function_map)
      {
        if (!f.second.body_available)
          continue;
        const std::string caller = f.first.as_string();
        forall_goto_program_instructions (i_it, f.second.body)
        {
          if (i_it->is_function_call())
          {
            const auto &fc = to_code_function_call2t(i_it->code);

            // Direct calls have a symbol; indirect calls (function
            // pointers) fall back to pretty-printing the expression.
            std::string callee;
            if (is_symbol2t(fc.function))
              callee = to_symbol2t(fc.function).get_symbol_name();
            else
              callee = from_expr(ns, "", fc.function);

            // Pretty-print each actual argument as a comma-separated list
            std::string args;
            for (size_t i = 0; i < fc.operands.size(); i++)
            {
              if (i > 0)
                args += ", ";
              args += from_expr(ns, "", fc.operands[i]);
            }

            std::string loc;
            if (!i_it->location.get_file().empty())
            {
              const auto &file = i_it->location.get_file();
              const auto &line = i_it->location.get_line();

              if (!line.empty())
                loc = " [" + file.as_string() + ":" + line.as_string() + "]";
              else
                loc = " [" + file.as_string() + "]";
            }
            log_status("{} -> {}({}){}", caller, callee, args, loc);
          }
        }
      }
      std::exit(0);
    }

    // Translate the GOTO program to C and output it into the log or
    // a specified output file
    if (cmdline.isset("goto2c"))
    {
      // Creating a translator here
      goto2ct goto2c(
        ns, goto_functions, cmdline.isset("goto2c-structured-loops"));
      goto2c.preprocess();
      goto2c.check();
      std::string res = goto2c.translate();

      const std::string &filename = options.get_option("output");
      if (!filename.empty())
      {
        // Outputting the translated program into the output file
        std::ofstream out(filename);
        assert(out);
        out << res;
      }
      else
        std::cout << res;
      get_goto_program_status = 0;
      return true;
    }

    translate_to_lean_if_requested(cmdline, options, ns, goto_functions);
  }

  catch (const char *e)
  {
    log_error("{}", e);
    return true;
  }

  catch (const std::string &e)
  {
    log_error("{}", e);
    return true;
  }

  return false;
}

// Print the preprocessed input program. Returns true on an error.
bool esbmc_parseoptionst::preprocessing()
{
  if (cmdline.args.size() != 1)
  {
    log_error("Please provide one program to preprocess");
    return true;
  }

  optionst options;
  get_command_line_options(options);

  const std::string &filename = cmdline.args[0];
  config.language.lid = language_id_by_path(filename);
  const std::unique_ptr<languaget> language(
    config.language.lid == language_idt::NONE
      ? nullptr
      : new_language(config.language.lid));
  if (!language)
  {
    log_error("failed to figure out type of file {}", filename);
    return true;
  }
  return language->preprocess(filename);
}
