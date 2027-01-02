#include <ac_config.h>

#ifndef _WIN32
extern "C"
{
#  include <fcntl.h>
#  include <unistd.h>

#  ifdef HAVE_SENDFILE_ESBMC
#    include <sys/sendfile.h>
#  endif

#  include <sys/resource.h>
#  include <sys/time.h>
#  include <sys/types.h>
}
#endif

#include <esbmc/bmc.h>
#include <esbmc/esbmc_parseoptions.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/trace/goto_trace.h>
#include <optional>
#include <unordered_set>
#include <goto-symex/trace/sarif.h>
#include <util/base/cwe_mapping.h>
#include <util/base/yaml_parser.h>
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
#include <limits>
#include <util/expr/base_type.h>
#include <util/expr/expr_util.h>
#include <iostream>
#include <fstream>
#include <goto-programs/add_race_assertions.h>
#include <goto-programs/add_restrict_assertions.h>
#include <goto-programs/goto_atomicity_check.h>
#include <goto-programs/goto_check.h>
#include <goto-programs/goto_convert_functions.h>
#include <goto-programs/goto_inline.h>
#include <goto-programs/goto_k_induction.h>
#include <goto-programs/goto_divergence_markers.h>
#include <goto-programs/goto_termination.h>
#include <esbmc/ranking_synthesis.h>
#include <esbmc/non_termination.h>
#include <goto-programs/goto_loop_simplify.h>
#include <goto-programs/goto_loop_invariant.h>
#include <goto-programs/abstract-interpretation/interval_analysis.h>
#include <goto-programs/abstract-interpretation/gcse.h>
#include <goto-programs/loop_numbers.h>
#include <goto-programs/goto_binary_reader.h>
#include <goto-programs/read_cbmc_goto_object.h>
#include <goto-programs/write_goto_binary.h>
#include <goto-programs/remove_no_op.h>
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
#  ifdef __GLIBC__
#    include <execinfo.h>
#  endif
#endif

#ifdef ENABLE_GOTO_CONTRACTOR
#  include <goto-programs/goto_contractor.h>
#endif

// The back edge of the innermost loop that leaves through @p marker: one that
// jumps to it, holds it (a return exit), or falls through to it (a do-while).
static std::optional<goto_programt::const_targett> loop_of_marker(
  const goto_functionst &goto_functions,
  goto_programt::const_targett marker)
{
  std::optional<goto_programt::const_targett> best;
  const auto fn = goto_functions.function_map.find(marker->function);
  if (fn == goto_functions.function_map.end())
    return best;
  const goto_programt::instructionst &body = fn->second.body.instructions;
  const unsigned m = marker->location_number;
  for (auto b = body.begin(); b != body.end(); ++b)
  {
    if (!b->is_backwards_goto())
      continue;
    const auto h = b->targets.front();
    const unsigned lo = h->location_number;
    const unsigned hi = b->location_number;
    bool exits = (m >= lo && m <= hi) || std::next(b) == marker;
    for (auto p = h; !exits && p != std::next(b); ++p)
      exits =
        p->is_goto() && !p->targets.empty() && p->targets.front() == marker;
    if (exits && (!best || lo > (*best)->targets.front()->location_number))
      best = b;
  }
  return best;
}

using function_sett = std::unordered_set<irep_idt, irep_id_hash>;
using instruction_sett =
  std::unordered_set<const goto_programt::instructiont *>;

static const goto_functionst::function_mapt::value_type *callee_of(
  const goto_functionst &goto_functions,
  const goto_programt::instructiont &i)
{
  if (!i.is_function_call())
    return nullptr;
  const expr2tc &f = to_code_function_call2t(i.code).function;
  if (!is_symbol2t(f))
    return nullptr;
  const auto it = goto_functions.function_map.find(to_symbol2t(f).thename);
  if (
    it == goto_functions.function_map.end() || !it->second.body_available ||
    it->second.body.instructions.empty())
    return nullptr;
  return &*it;
}

// Successors of @p it on a path the inductive step keeps once it shows every
// termination marker unreachable: a marker (a false ASSERT) ends the path, as
// get_successors already has it, and a call falls through only to a callee in
// @p returns.
static goto_programt::const_targetst live_successors(
  const goto_functionst &goto_functions,
  const function_sett &returns,
  const goto_programt &body,
  goto_programt::const_targett it)
{
  goto_programt::const_targetst next;
  const auto *callee = callee_of(goto_functions, *it);
  if (!callee || returns.contains(callee->first))
    body.get_successors(it, next);
  return next;
}

// Whether a live path from @p from reaches @p to through @p body's
// instructions numbered [lo, hi].
static bool live_path(
  const goto_functionst &goto_functions,
  const function_sett &returns,
  const goto_programt &body,
  goto_programt::const_targett from,
  goto_programt::const_targett to,
  unsigned lo,
  unsigned hi)
{
  instruction_sett seen;
  std::vector<goto_programt::const_targett> work{from};
  while (!work.empty())
  {
    const auto it = work.back();
    work.pop_back();
    if (it == to)
      return true;
    if (
      it == body.instructions.end() || it->location_number < lo ||
      it->location_number > hi || !seen.insert(&*it).second)
      continue;
    for (const auto &n : live_successors(goto_functions, returns, body, it))
      work.push_back(n);
  }
  return false;
}

// The functions with a live path from entry to END_FUNCTION.
static function_sett returning_functions(const goto_functionst &goto_functions)
{
  function_sett returns;
  for (bool changed = true; changed;)
  {
    changed = false;
    for (const auto &[id, fn] : goto_functions.function_map)
      if (
        fn.body_available && !fn.body.instructions.empty() &&
        !returns.contains(id) &&
        live_path(
          goto_functions,
          returns,
          fn.body,
          fn.body.instructions.begin(),
          std::prev(fn.body.instructions.end()),
          0,
          std::numeric_limits<unsigned>::max()))
      {
        returns.insert(id);
        changed = true;
      }
  }
  return returns;
}

// The instructions a live path from the entry point reaches.
static instruction_sett live_instructions(
  const goto_functionst &goto_functions,
  const function_sett &returns)
{
  instruction_sett live;
  std::vector<std::pair<const goto_programt *, goto_programt::const_targett>>
    work;
  const auto enter = [&work](const goto_functiont &fn) {
    work.emplace_back(&fn.body, fn.body.instructions.begin());
  };
  const auto main = goto_functions.function_map.find(goto_functions.main_id());
  if (main != goto_functions.function_map.end())
    enter(main->second);
  while (!work.empty())
  {
    const auto [body, it] = work.back();
    work.pop_back();
    if (it == body->instructions.end() || !live.insert(&*it).second)
      continue;
    if (const auto *callee = callee_of(goto_functions, *it))
      enter(callee->second);
    for (const auto &n : live_successors(goto_functions, returns, *body, it))
      work.emplace_back(body, n);
  }
  return live;
}

// The back edges of the loops that can run forever in the refuting inductive
// step: a live path reaches the back edge from the entry point and leads from
// the loop head to it, and the ranking check did not prove the loop
// terminating.
static instruction_sett loops_that_may_run_forever(
  const goto_functionst &goto_functions,
  const std::vector<locationt> &terminating_loops)
{
  const function_sett returns = returning_functions(goto_functions);
  const instruction_sett live = live_instructions(goto_functions, returns);
  instruction_sett forever;
  for (const auto &[id, fn] : goto_functions.function_map)
    for (auto b = fn.body.instructions.begin(); b != fn.body.instructions.end();
         ++b)
    {
      if (!b->is_backwards_goto() || !live.contains(&*b))
        continue;
      const auto head = b->targets.front();
      const std::string at = head->location.as_string();
      if (
        live_path(
          goto_functions,
          returns,
          fn.body,
          head,
          b,
          head->location_number,
          b->location_number) &&
        std::none_of(
          terminating_loops.begin(),
          terminating_loops.end(),
          [&at](const locationt &l) { return l.as_string() == at; }))
        forever.insert(&*b);
    }
  return forever;
}

// Whether one user loop that can run forever holds, between its head and back
// edge, the line of every cycle waypoint of the witness. Validation applies a
// cycle waypoint once and the inductive step proves non-termination on its
// own, so this is what keeps it from confirming a cycle that is not passed
// infinitely often. A cycle in a function the loop calls is not accepted.
static bool cycle_on_loop_that_may_run_forever(
  const goto_functionst &goto_functions,
  const std::vector<locationt> &terminating_loops,
  const std::vector<waypoint> &waypoints)
{
  std::vector<irep_idt> lines;
  for (const waypoint &wp : waypoints)
    if (wp.action == waypoint::cycle)
      lines.push_back(wp.line_id);

  const instruction_sett forever =
    loops_that_may_run_forever(goto_functions, terminating_loops);
  for (const auto &[id, fn] : goto_functions.function_map)
  {
    if (fn.body.hide)
      continue;
    for (auto b = fn.body.instructions.begin(); b != fn.body.instructions.end();
         ++b)
      if (
        forever.contains(&*b) &&
        std::all_of(lines.begin(), lines.end(), [&](const irep_idt &line) {
          return std::any_of(
            goto_programt::const_targett(b->targets.front()),
            std::next(b),
            [&line](const goto_programt::instructiont &i) {
              return !line.empty() && i.location.get_line() == line;
            });
        }))
        return true;
  }
  return false;
}

static std::optional<goto_programt::const_targett> find_termination_marker(
  const goto_functionst &goto_functions,
  const std::vector<locationt> &terminating_loops)
{
  // Anchor candidates, best first. A user-source location always beats a
  // library helper: goto_termination inserts per-loop markers into helpers
  // too (see the marker pass there), and __ESBMC_atexit_handler's
  // `while (atexit_count > 0)` is linked into every program. Since
  // function_map is ordered by mangled id, `c:@F@__ESBMC_atexit_handler`
  // sorts before `c:@F@main`, so scanning without this rank anchors the
  // CWE to ESBMC's own stdlib.c instead of the user's loop.
  //
  // A loop that cannot run forever in the refuting inductive step ranks last:
  // one only reached past a marker, which that step showed unreachable (in a
  // function nothing calls, or past another loop's exit), one that leaves on
  // every pass, or one the ranking check proved terminating. The YAML cycle
  // waypoint names the marker's loop, and a validator rejects one that is not
  // passed infinitely often.
  enum anchor_rankt
  {
    USER_LOOP = 0,
    USER_ABORT,
    LIB_LOOP,
    LIB_ABORT,
    FINITE_LOOP,
    NO_ANCHOR
  };

  const instruction_sett forever =
    loops_that_may_run_forever(goto_functions, terminating_loops);
  const auto may_run_forever = [&](goto_programt::const_targett marker) {
    const auto back_edge = loop_of_marker(goto_functions, marker);
    return back_edge && forever.contains(&**back_edge);
  };

  goto_programt::const_targett marker;
  anchor_rankt best = NO_ANCHOR;
  for (const auto &fn : goto_functions.function_map)
  {
    if (!fn.second.body_available)
      continue;
    const bool is_lib = fn.second.body.hide;
    for (auto it = fn.second.body.instructions.begin();
         best != USER_LOOP && it != fn.second.body.instructions.end();
         ++it)
    {
      if (!it->is_assert())
        continue;
      const std::string mc = it->location.comment().as_string();
      anchor_rankt rank;
      if (mc == "termination per-loop marker")
        rank = is_lib ? LIB_LOOP : USER_LOOP;
      else if (mc == "termination abort-call marker")
        rank = is_lib ? LIB_ABORT : USER_ABORT;
      else
        continue;
      if (rank < best && !may_run_forever(it))
        rank = FINITE_LOOP;
      if (rank < best)
      {
        marker = it;
        best = rank;
      }
    }
    if (best == USER_LOOP)
      break;
  }
  if (best == NO_ANCHOR)
    return std::nullopt;
  return marker;
}

// Emit CWE-835 (non-termination / infinite loop) into the structured
// outputs when --termination refutes the termination property.
//
// A non-termination verdict is proven by UNSAT at a loop exit marker, so
// unlike a normal property violation it has no counterexample trace to
// drive the structured emitters. We synthesise a single-step trace
// anchored to a real termination-marker ASSERT instruction: that gives a
// valid `pc` and a source location, and lets the existing emitters reuse
// the util/cwe_mapping single source of truth (@p comment matches the
// "non-terminating execution" rule -> CWE-835).
//
// CWE-835 is a loop weakness, so a per-loop marker is preferred as the
// anchor; an abort-call marker is only a fallback. Markers in library
// helpers (body.hide) rank below both, so the anchor never lands in
// ESBMC's own installed sources. The inductive-step verdict is a
// whole-program property, so with several loops present the chosen
// marker is a best-effort representative location — only the CWE id
// (835) is guaranteed, not that it is the specific non-terminating loop.
static void report_non_termination_at(
  optionst &options,
  const namespacet &ns,
  goto_programt::const_targett anchor,
  const locationt &cycle,
  const std::string &comment)
{
  // The YAML witness has no CWE field, so it carries only the cycle waypoint.
  const bool want_yaml = !options.get_option("witness-output-yaml").empty();
  const bool want_sarif = !options.get_option("sarif-output").empty();
  const bool want_graphml =
    !options.get_option("witness-output-graphml").empty();
  const bool want_json = options.get_bool_option("generate-json-report");
  if (!(want_sarif || want_graphml || want_json || want_yaml))
    return;

  goto_tracet trace;
  goto_trace_stept step;
  step.step_nr = 1;
  step.thread_nr = 0;
  step.type = symex_targett::ASSERT;
  step.guard = false; // a violated assert
  step.pc = anchor;
  step.comment = comment;
  trace.steps.push_back(step);

  if (want_graphml)
    violation_graphml_goto_trace(options, ns, trace);
  if (want_yaml)
    non_termination_yaml_goto_trace(options, cycle);
  if (want_json)
    generate_json_report("1", ns, trace);
  if (want_sarif)
    sarif_goto_trace(options, ns, trace);
}

static void report_non_termination_cwe(
  optionst &options,
  const namespacet &ns,
  const goto_functionst &goto_functions,
  const std::string &comment,
  const std::optional<locationt> &proved_loop,
  const std::vector<locationt> &terminating_loops)
{
  const auto marker =
    find_termination_marker(goto_functions, terminating_loops);
  if (!marker)
    return;
  // The recurrent-set check names its loop; the inductive step does not,
  // so the marker's loop is a best-effort pick when there are several. A
  // cycle waypoint must be passed on every iteration, and the marker itself
  // sits on the loop's exit path, which runs at most once.
  const auto back_edge = loop_of_marker(goto_functions, *marker);
  report_non_termination_at(
    options,
    ns,
    *marker,
    proved_loop ? *proved_loop
    : back_edge ? (*back_edge)->targets.front()->location
                : (*marker)->location,
    comment);
}

static void report_divergent_loop(
  optionst &options,
  const namespacet &ns,
  goto_programt::const_targett marker,
  uint64_t k_step)
{
  const std::string comment = fmt::format(
    "Base case reaches a non-terminating execution (k = {})", k_step);
  // The marker sits on the loop head, which every iteration passes.
  report_non_termination_at(options, ns, marker, marker->location, comment);
  std::string msg = "\n" + comment + "\n";
  const std::string cwes = format_cwe_list(cwe_for(comment));
  if (!cwes.empty())
    msg += "CWE: " + cwes + "\n";
  msg += "VERIFICATION FAILED";
  log_fail("{}", msg);
}

/// Runs the base case on divergence_program and returns the divergence
/// marker it reaches within @p k_step unwindings, if any.
std::optional<goto_programt::const_targett>
esbmc_parseoptionst::reach_divergent_loop(
  const optionst &options,
  uint64_t k_step)
{
  // Witness validation must confirm the witness's own cycle, not any.
  if (
    !divergence_program ||
    options.get_bool_option("validate-violation-witness"))
    return std::nullopt;

  optionst reach = options;
  for (const char *check :
       {"memory-leak-check", "deadlock-check", "data-races-check"})
    reach.set_option(check, false);
  // An invalid access is undefined behaviour the real program may crash on,
  // so it ends the path instead of being checked or ignored.
  reach.set_option("no-pointer-check", false);
  reach.set_option("no-bounds-check", false);
  reach.set_option("conv-assert-to-assume", true);
  // The run itself reports nothing: a violation that is not a marker decides
  // nothing, and the caller reports a marker.
  reach.set_option("result-only", true);

  log_status("Checking whether a divergent loop is reachable");
  const auto table = goto_functionst::property_verdicts.checkpoint();
  const VerbosityLevel verbosity = messaget::state.verbosity;
  messaget::state.verbosity = std::min(verbosity, VerbosityLevel::Warning);
  const bool violated =
    is_base_case_violated(reach, *divergence_program, k_step).is_true();
  messaget::state.verbosity = verbosity;
  const auto results = goto_functionst::property_verdicts.snapshot();
  goto_functionst::property_verdicts.restore(table);
  if (!violated)
    return std::nullopt;

  for (const auto &[id, f] : divergence_program->function_map)
    for (auto it = f.body.instructions.begin(); it != f.body.instructions.end();
         ++it)
    {
      if (
        !it->is_assert() ||
        it->location.comment().as_string() != divergence_marker_comment)
        continue;
      const auto result =
        results.find(property_key(*it, divergence_marker_comment));
      if (
        result != results.end() &&
        result->second.verdict == property_verdictt::Failed)
        return it;
    }
  return std::nullopt;
}

/// Give this run one property table for all its k steps, where it should have
/// one: the strategy then owns the verdict store, each phase records into it,
/// and the table is printed once where the run concludes. A coverage run
/// reports reachability rather than properties and resets per pass by design;
/// --termination asks about the loops, not the assertions; and a run that only
/// emits a formula decides nothing to put in a table; so none of them join in.
static void adopt_one_property_table(optionst &options, bool is_coverage)
{
  if (
    !options.get_bool_option("multi-property") || is_coverage ||
    options.get_bool_option("termination") ||
    options.get_bool_option("dead-code-check") ||
    options.get_bool_option("show-vcc") ||
    options.get_bool_option("program-only") ||
    options.get_bool_option("smt-formula-only"))
    return;

  options.set_option("k-step-property-table", true);
  goto_functionst::property_verdicts.clear();
}

/// Records a base case's violation. The run ends there unless
/// --multi-property keeps it looking for the claims violated at a larger k,
/// which --multi-stop-at-violation turns off.
static bool ends_at_violation(optionst &options, bool &any_violation_found)
{
  any_violation_found = true;
  // Suppresses report_result's VERIFICATION SUCCESSFUL at the later k steps
  // that find no new violation.
  options.set_option("kind-violation-found", true);
  return !options.get_bool_option("multi-property") ||
         options.get_bool_option("multi-stop-at-violation");
}

/// Whether the forward condition and inductive step may follow the base case:
/// a proof needs the base case refuted, not merely left unviolated. A
/// formula-only run decides no phase, so each still emits its formula. In one
/// property table, a claim a weak loop invariant leaves unknown has its own
/// row, so the others can still be proved.
static bool may_follow_base_case(const optionst &options, const tvt &base_case)
{
  return base_case.is_false() || options.get_bool_option("smt-formula-only") ||
         (options.get_bool_option("k-step-property-table") &&
          options.get_bool_option("base-case-weak-invariant"));
}

// The bound after @p k: k * factor + inc. A base case at a bound covers every
// smaller one, so a factor above 1 skips bounds without missing a violation
// (#13445). It does not skip @p last_inductive_step, past which no inductive
// step runs, or @p max.
//
// Under --k-step-max-jump, a nonzero @p max_jump, only a base case that ended
// with every path @p inside_loop lets the factor skip bounds, by at most
// @p max_jump: a slightly larger bound rarely decides the program there
// (#13762). A skipped bound can delay an answer, never change it.
static uint64_t next_k_step(
  uint64_t k,
  uint64_t factor,
  uint64_t inc,
  uint64_t max_jump,
  bool inside_loop,
  uint64_t last_inductive_step,
  uint64_t max)
{
  auto advance = [k](uint64_t by, uint64_t add) {
    constexpr uint64_t top = std::numeric_limits<uint64_t>::max();
    return k > (top - add) / by ? top : (k * by) + add;
  };
  uint64_t next = advance(factor, inc);
  if (max_jump > 0)
  {
    const uint64_t step = advance(1, inc);
    next =
      inside_loop ? std::max(step, std::min(next, advance(1, max_jump))) : step;
  }
  if (factor > 1)
    for (const uint64_t stop : {last_inductive_step, max})
      if (k < stop && stop < next)
        next = stop;
  return next;
}

// The largest bound the k steps may reach.
static uint64_t max_k_step_of(const cmdlinet &cmdline)
{
  return cmdline.isset("unlimited-k-steps")
           ? std::numeric_limits<uint64_t>::max()
           : strtoul(cmdline.getval("max-k-step"), nullptr, 10);
}

// Options under which symex adds claims that no GOTO ASSERT shows, or under
// which the run owes output that an answer before the k steps would skip.
static bool
adds_claims_or_output(const optionst &options, const cmdlinet &cmdline)
{
  static const char *const names[] = {
    // Claims symex adds
    "termination",
    "enable-unreachability-intrinsic",
    "memory-leak-check",
    "deadlock-check",
    "data-races-check",
    "data-races-check-only",
    "partial-order",
    "loop-write-check",
    "printf-check",
    "volatile-check",
    "double-assign-check",
    "struct-fields-check",
    "unknown-method-args-check",
    "check-guard-subsumption",
    "ltl",
    // Output beyond the verdict and its witness, or a witness to check
    "multi-property",
    "dead-code-check",
    "witness",
    "validate-correctness-witness",
    "validate-violation-witness",
    "show-vcc",
    "program-only",
    "program-too",
    "smt-formula-only",
    "smt-formula-too",
    "smt-model",
    "symex-ssa-trace",
    "ssa-trace",
    "ssa-symbol-table",
    "show-symex-value-sets",
    "check-vacuity",
    "memstats",
    "proof-cache",
    "cov-report-json",
    "generate-json-report",
    "generate-html-report",
    "sarif-output",
    "generate-testcase",
    "generate-ctest-testcase",
    "ts-bmc",
    "ts-pdr"};
  // The stack limits default to -1, so their values say whether they are on.
  return atol(options.get_option("stack-limit").c_str()) > 0 ||
         atol(options.get_option("total-stack-limit").c_str()) > 0 ||
         std::any_of(std::begin(names), std::end(names), [&](auto name) {
           return cmdline.isset(name) || options.get_bool_option(name);
         });
}

// Whether symex may claim something at @p call: it checks each argument
// against the callee's parameter (goto_symext::argument_value), and a call
// through a pointer may reach callees this check does not follow.
static bool call_may_claim(
  const code_function_call2t &call,
  const goto_functionst &goto_functions,
  const namespacet &ns)
{
  if (!is_symbol2t(call.function))
    return true;
  const auto it =
    goto_functions.function_map.find(to_symbol2t(call.function).thename);
  // Without a body, symex runs a builtin, whose claims are pointer checks or
  // come from the options above, or returns a nondet value.
  if (it == goto_functions.function_map.end() || !it->second.body_available)
    return false;
  const type2tc &type = it->second.type;
  if (is_nil_type(type) || !is_code_type(type))
    return true;
  const std::vector<type2tc> &params = to_code_type(type).arguments;
  auto converts = [](const type2tc &t) {
    return is_number_type(t) || is_pointer_type(t);
  };
  for (size_t n = 0; n < params.size() && n < call.operands.size(); ++n)
  {
    const expr2tc &arg = call.operands[n];
    if (
      !is_nil_expr(arg) && !base_type_eq(params[n], arg->type, ns) &&
      !(converts(params[n]) && converts(arg->type)))
      return true;
  }
  return false;
}

// Whether symex may claim something at @p instr with pointer checks off: an
// ASSERT it does not skip, a call, a VLA's size (bound_dynamic_object_size), or
// a side effect but malloc and nondet, such as va_arg's va_start check.
static bool instruction_may_claim(
  const goto_programt::instructiont &instr,
  const goto_functionst &goto_functions,
  const optionst &options,
  const namespacet &ns)
{
  if (instr.is_assert())
    return !is_true(instr.guard) &&
           !(options.get_bool_option("no-assertions") &&
             instr.location.user_provided() &&
             instr.location.property() != "instrumented assertion");
  if (
    (instr.is_function_call() &&
     call_may_claim(to_code_function_call2t(instr.code), goto_functions, ns)) ||
    (instr.is_assign() &&
     is_dynamic_size2t(to_code_assign2t(instr.code).target) &&
     !options.get_bool_option("no-vla-size-check")))
    return true;
  bool found = false;
  std::function<void(const expr2tc &)> visit = [&](const expr2tc &e) {
    if (found || is_nil_expr(e))
      return;
    if (is_sideeffect2t(e))
      found = to_sideeffect2t(e).kind != sideeffect_allockind::malloc &&
              to_sideeffect2t(e).kind != sideeffect_allockind::nondet;
    e->foreach_operand(visit);
  };
  visit(instr.code);
  visit(instr.guard);
  return found;
}

// Whether a k-induction run has no claim to check at any k (#13428). Only C
// with pointer checks off qualifies, as symex otherwise claims at every
// dereference; any case this cannot rule out keeps the k steps.
static bool k_induction_without_claims(
  const optionst &options,
  const cmdlinet &cmdline,
  const goto_functionst &goto_functions,
  const namespacet &ns,
  bool is_coverage)
{
  if (
    !options.get_bool_option("k-induction") || is_coverage ||
    config.language.lid != language_idt::C ||
    !options.get_bool_option("no-pointer-check") ||
    adds_claims_or_output(options, cmdline))
    return false;
  for (const irep_idt &id : reachable_functions(goto_functions))
  {
    const auto it = goto_functions.function_map.find(id);
    if (it == goto_functions.function_map.end() || !it->second.body_available)
      continue;
    for (const goto_programt::instructiont &instr :
         it->second.body.instructions)
      if (instruction_may_claim(instr, goto_functions, options, ns))
        return false;
  }
  return true;
}

// This method iteratively applies one of the verification strategies
// for different unwinding bounds up to the specified maximum depth.
//
// ESBMC features 4 verification strategies:
//
//  1) Incremental
//  2) Termination
//  3) Falsification
//  4) k-induction
//
// Applying a strategy in this context means solving a particular sequence
// of decision problems from the list below for the given unwinding bound k:
//
//  - Base case             (see "is_base_case_violated")
//  - Forward condition     (see "does_forward_condition_hold")
//  - Inductive step        (see "is_inductive_step_violated")
//
// \param options - options for setting the verification strategy
// and controlling symbolic execution
// \param goto_functions - GOTO program under verification
int esbmc_parseoptionst::do_bmc_strategy(
  optionst &options,
  goto_functionst &goto_functions)
{
  // Get max number of iterations
  uint64_t max_k_step = max_k_step_of(cmdline);

  // Get the increment, and the factor k is scaled by first (#13445)
  unsigned k_step_inc = strtoul(cmdline.getval("k-step"), nullptr, 10);
  const uint64_t k_step_factor =
    strtoul(cmdline.getval("k-step-factor"), nullptr, 10);
  const uint64_t last_inductive_step =
    strtoul(cmdline.getval("max-inductive-step"), nullptr, 10);
  const uint64_t max_jump =
    strtoul(cmdline.getval("k-step-max-jump"), nullptr, 10);

  // Get the start of the base-case, default 1
  unsigned k_step_base = strtoul(cmdline.getval("base-k-step"), nullptr, 10);

  // For pytest test generation
  pytest_generator pytest_gen;

  // For ctest test generation
  ctest_generator ctest_gen;

  if (k_step_base >= max_k_step)
  {
    log_error(
      "--base-k-step ({}) must be smaller than --max-k-step ({}).",
      k_step_base,
      max_k_step);
    return 1;
  }

  // Without a claim the program holds at every k, and a loop that the
  // inductive step cannot havoc would keep the k steps going forever.
  if (
    k_induction_without_claims(
      options, cmdline, goto_functions, namespacet(context), is_coverage))
  {
    write_correctness_witnesses(options, namespacet(context), goto_tracet());
    log_success("\nThe program has no claim to check\nVERIFICATION SUCCESSFUL");
    return 0;
  }

  // Track whether any violation was found across all k steps.
  // In multi-property mode the loop continues past a violation to check
  // remaining properties, so we must remember the failure for the final
  // verdict.
  bool any_violation_found = false;

  drop_unproved_interval_bounds(options, goto_functions);

  // One property table for the whole run, rather than one per k step with the
  // ids renumbered per equation. The calls to
  // report_k_step_property_table below print it where the k steps run out,
  // i.e. where no phase concluded the run and so none of them reported; they
  // are no-ops when this run keeps a table per phase.
  adopt_one_property_table(options, is_coverage);

  // Helper: emit the final verdict and return the correct exit code once a
  // proof or refutation has been found.  In multi-property mode the loop may
  // have continued past an earlier violation, so we must return 1 even when
  // the closing step (FC/IS) itself succeeds.
  auto conclude = [&] -> int {
    // A coverage run measures reachability; it neither proved nor refuted
    // anything about the program, so it emits no verdict and always exits 0.
    // report_coverage has already printed the completeness line.
    if (is_coverage)
      return 0;
    if (any_violation_found)
    {
      log_fail("\nVERIFICATION FAILED");
      return 1;
    }
    return 0;
  };

  // Where a run ends at a violation: a single BMC run has printed its verdict,
  // while a --multi-property run has yet to print its table and verdict.
  auto end_at_violation = [&] -> int {
    if (!options.get_bool_option("multi-property"))
      return 1;
    report_k_step_property_table(options, goto_functions, namespacet(context));
    return conclude();
  };

  // Trying bounds from "k_step_base" to "max_k_step" (see next_k_step)
  uint64_t last_k_step = k_step_base;
  for (uint64_t k_step = k_step_base; k_step <= max_k_step;
       k_step = next_k_step(
         k_step,
         k_step_factor,
         k_step_inc,
         max_jump,
         options.get_bool_option("base-case-inside-loop"),
         last_inductive_step,
         max_k_step))
  {
    last_k_step = k_step;
    // k-induction
    if (options.get_bool_option("k-induction"))
    {
      const tvt base_case =
        is_base_case_violated(options, goto_functions, k_step);
      if (
        base_case.is_true() && ends_at_violation(options, any_violation_found))
        return end_at_violation();
      if (options.get_bool_option("base-case-out-of-memory"))
      {
        log_status("The base case ran out of memory at k = {}", k_step);
        break;
      }
      const bool may_prove = may_follow_base_case(options, base_case);

      // if the property is proven violated in the bs, it's unnecessary to
      // further run fw and is this will make the trace looks cleaner yet might
      // lead to an extra round to terminate the verification
      if (
        may_prove &&
        does_forward_condition_hold(options, goto_functions, k_step).is_false())
      {
        if (is_coverage)
          report_coverage(
            options,
            goto_functions.reached_claims,
            goto_functions.reached_mul_claims,
            pytest_gen,
            ctest_gen);
        return conclude();
      }

      // Don't run inductive step for k_step == 1
      if (
        (k_step > 1) && (may_prove && is_inductive_step_violated(
                                        options, goto_functions, k_step)
                                        .is_false()))

      {
        if (is_coverage)
          report_coverage(
            options,
            goto_functions.reached_claims,
            goto_functions.reached_mul_claims,
            pytest_gen,
            ctest_gen);
        return conclude();
      }
    }
    // termination
    if (options.get_bool_option("termination"))
    {
      // `assert(false)` was inserted after main() and every loop havoc'd
      // by goto_termination. Property: "all executions terminate".
      //
      //   - Forward condition UNSAT at k:
      //       All states up to depth k are reachable — loops have fully
      //       unwound within k iters. Universal termination proven.
      //       Property HOLDS → return 0.
      //
      //   - Inductive step UNSAT at k:
      //       From no havoc'd iterate can the program reach end-of-main
      //       within k iters. A non-terminating execution exists.
      //       Property REFUTED → return 1.
      //
      // IS SAT is NOT a success condition: it only witnesses one
      // terminating path from one havoc'd state, which doesn't prove
      // all paths terminate.
      //
      // IS UNSAT is only sound when the k-induction havoc actually
      // covered the loop variables. Under --add-symex-value-sets,
      // loops that only modify pointers are SKIPPED by the havoc
      // transform (see goto_k_induction.cpp:91-94), so the IS just
      // runs the concrete initial state forward. IS UNSAT then means
      // "loop hasn't exited within k iters from initial state" —
      // which says nothing about non-termination; the loop may simply
      // need more iters. Disable the IS non-termination signal in
      // that mode and rely on FC alone.
      //
      // A linear ranking function proved every loop terminates (checked
      // once, before the havoc transform). This is k-independent, so
      // report success immediately without unwinding.
      if (options.get_bool_option("termination-ranking-proved"))
      {
        write_correctness_witnesses(
          options,
          namespacet(context),
          goto_tracet(),
          ranking_transition_invariants);
        log_success(
          "\nRanking function shows all executions terminate\n"
          "VERIFICATION SUCCESSFUL");
        return 0;
      }

      // The verdict of a check that found a loop running forever.
      auto non_terminating =
        [&](const std::string &comment, const std::optional<locationt> &loop) {
          const namespacet ns(context);
          report_non_termination_cwe(
            options, ns, goto_functions, comment, loop, terminating_loops);
          const std::string cwes = format_cwe_list(cwe_for(comment));
          std::string msg = "\n" + comment + "\n";
          if (!cwes.empty())
            msg += "CWE: " + cwes + "\n";
          msg += "VERIFICATION FAILED";
          log_fail("{}", msg);
          return 1;
        };

      // A recurrent-set non-termination check found an inductive R such
      // that every reachable state under R has an input continuation
      // staying in R and avoiding all exits (Gupta et al., POPL 2008).
      // The loop is non-terminating; report FAILED without unwinding.
      if (options.get_bool_option("termination-non-termination-proved"))
        return non_terminating(
          "Recurrent set shows a non-terminating execution",
          non_termination_loop);

      if (const auto marker = reach_divergent_loop(options, k_step))
      {
        report_divergent_loop(options, namespacet(context), *marker, k_step);
        return 1;
      }

      // Skip IS for k = 1 (degenerates to a base-case check).
      const tvt may_iterate =
        does_forward_condition_hold(options, goto_functions, k_step);
      if (may_iterate.is_false())
      {
        log_result(
          "\nForward condition shows all executions terminate "
          "(k = {:d})",
          k_step);
        return 0;
      }

      if (const auto loop = find_recurrent_state(options, k_step))
        return non_terminating(
          fmt::format(
            "Recurrent state shows a non-terminating execution (k = {})",
            k_step),
          loop);

      // IS UNSAT is only sound when k-induction actually havoc'd every
      // loop the property depends on. goto_k_induction skips a loop
      // when its modified set is empty — in that case
      // disable-inductive-step gets set mid-symex by the function-
      // pointer / recursion / concurrency hooks and the IS verdict is
      // treated as inconclusive below. Loops that modify only
      // pointers are gated by loop_is_is_unreliable in
      // goto_termination.cpp. The step claims that no execution that completes
      // an iteration ends, which holds of a program that runs none, so an
      // execution that exceeds k must be known to exist.
      if (k_step > 1 && may_iterate.is_true())
      {
        // The inductive step confirms a witness without reading where its
        // cycle is. A cycle off every loop the step can show runs forever is
        // UNKNOWN, not rejected: it may lie on a loop the step cannot decide.
        if (
          options.get_bool_option("validate-violation-witness") &&
          !cycle_on_loop_that_may_run_forever(
            goto_functions,
            terminating_loops,
            yaml_parser::get_waypoints(options.get_option("witness"))))
        {
          log_status("The witness cycle is not on a loop that can run forever");
          log_fail("VERIFICATION UNKNOWN");
          return 0;
        }
        tvt is_res =
          is_inductive_step_violated(options, goto_functions, k_step);
        if (is_res.is_false())
        {
          const std::string comment = fmt::format(
            "Inductive step shows a non-terminating execution (k = {})",
            k_step);
          const namespacet ns(context);
          report_non_termination_cwe(
            options,
            ns,
            goto_functions,
            comment,
            non_termination_loop,
            terminating_loops);
          const std::string cwes = format_cwe_list(cwe_for(comment));
          std::string msg = "\n" + comment;
          if (!cwes.empty())
            msg += "\nCWE: " + cwes;
          log_result("{}", msg);
          return 1;
        }
        // IS SAT or UNKNOWN — inconclusive, try larger k.
      }
    }
    // incremental-bmc
    if (options.get_bool_option("incremental-bmc"))
    {
      const tvt base_case =
        is_base_case_violated(options, goto_functions, k_step);
      if (
        base_case.is_true() && ends_at_violation(options, any_violation_found))
        return end_at_violation();
      if (options.get_bool_option("base-case-out-of-memory"))
      {
        log_status("The base case ran out of memory at k = {}", k_step);
        break;
      }
      const bool may_prove = may_follow_base_case(options, base_case);

      if (
        may_prove &&
        does_forward_condition_hold(options, goto_functions, k_step).is_false())
      {
        if (is_coverage)
          report_coverage(
            options,
            goto_functions.reached_claims,
            goto_functions.reached_mul_claims,
            pytest_gen,
            ctest_gen);
        return conclude();
      }
    }
    // falsification
    if (options.get_bool_option("falsification"))
    {
      const bool violated =
        is_base_case_violated(options, goto_functions, k_step).is_true();
      if (
        violated && !is_coverage &&
        ends_at_violation(options, any_violation_found))
        return end_at_violation();
      // A coverage run has no verdict to falsify, so nothing would ever stop
      // the escalation: without this it re-solves every goal at each bound and
      // prints one [Coverage] block per k step. One pass is what falsification
      // did here before the verdict was removed. multi_property_check has
      // already reported that pass, so return rather than fall through to the
      // max-k-step exit, whose reason would not apply.
      if (is_coverage)
        return 0;
    }
  }

  diagnose_unknown_properties(options, goto_functions, last_k_step);

  if (is_coverage)
  {
    // Exhausting the k steps bounds how much of the program was explored, so
    // goals that were never reached may simply lie beyond the last unwinding.
    note_cov_incomplete(
      "the run ended at the maximum k step without proving the program fully "
      "unwound; goals beyond that bound may never have been explored");
    report_coverage(
      options,
      goto_functions.reached_claims,
      goto_functions.reached_mul_claims,
      pytest_gen,
      ctest_gen);
    return 0;
  }

  report_k_step_property_table(options, goto_functions, namespacet(context));

  // A violation recorded at some earlier k settles the program: reporting
  // UNKNOWN here would contradict the counterexamples already printed, and
  // exit 0 would say the run found nothing.
  if (any_violation_found)
    return conclude();

  log_status("Unable to prove or falsify the program, giving up.");
  log_fail("VERIFICATION UNKNOWN");
  return 0;
}

// This is a wrapper method that does a single round of
// symbolic execution of the given GOTO program and creates
// a decision problem specified by the verification options.
// In brief, they are used to control what assertions and
// assumptions are injected into the verified bounded trace
// during symbolic execution.
//
// \param bmc - the bmc object that contains all the necessary
// information (see below) to perform a single run of Bounded Model Checking:
//
//  1) GOTO program,
//  2) verification options.
//  3) program context,
// Iterative deepening on the context bound (issue #6480): unbounded DFS can
// strand a counterexample that needs few switches but sits deep in DFS order.
//
// Each round under-approximates the schedule space, so a violation at any bound
// is genuine. The converse needs cs_bound_pruned: "no violation at bound k" is
// a proof only once a round completes without the bound cutting anything.
int esbmc_parseoptionst::do_context_bound_deepening(
  optionst &options,
  goto_functionst &goto_functions)
{
  const int max_cb = atoi(options.get_option("max-context-bound").c_str());

  if (max_cb < 1)
  {
    log_error("--max-context-bound ({}) must be at least 1.", max_cb);
    return 6;
  }

  const bool measures_coverage =
    options.get_bool_option("coverage-measurement");
  options.set_option("suppress-bounded-success", true);

  for (int cb = 1; cb <= max_cb; ++cb)
  {
    options.set_option("context-bound", std::to_string(cb));

    bmct bmc(goto_functions, options, context);
    log_progress("Checking with context bound {}", cb);

    const int res = do_bmc(bmc);

    if (res == P_SATISFIABLE)
      return 1;

    // A solver failure or SMT-LIB-only emission says nothing about deeper
    // bounds, so stop rather than deepen.
    if (res != P_UNSATISFIABLE)
      return res;

    if (!bmc.cs_bound_pruned)
    {
      options.set_option("suppress-bounded-success", false);
      // The probes of a coverage run say nothing about the program's claims.
      // start_bmc maps an unknown verdict to UNSAT for the exit code.
      if (
        !measures_coverage &&
        (bmc.violates_only_the_abstraction() || !bmc.proves_the_program()))
      {
        log_fail("\nVERIFICATION UNKNOWN");
        return 0;
      }
      log_status(
        "Context bound {} covered every interleaving; result is not bounded by "
        "it",
        cb);
      if (!measures_coverage)
        log_success("\nVERIFICATION SUCCESSFUL");
      return 0;
    }
  }

  if (measures_coverage)
  {
    note_cov_incomplete(
      "the run ended at --max-context-bound with thread schedules left; goals "
      "that need more context switches were never explored");
    return 0;
  }

  log_status(
    "Reached --max-context-bound ({}) with the schedule space still truncated; "
    "the program is safe only up to that many context switches",
    max_cb);
  log_fail("VERIFICATION UNKNOWN");
  return 0;
}

// Falsification-only pre-pass over a deepening context bound (#6831, #6939).
//
// --incremental-context-bound cannot compose with the unwinding strategies
// because both would own the verdict (driver.cpp, #6480). This composes by
// giving up the half that collides: every round here under-approximates -- the
// context bound truncates the schedule space and the unwind bound truncates the
// loops -- so a violation is genuine, while finding none is not evidence of
// anything and is not reported. The chosen strategy then runs untouched.
// Returns an exit code when the pre-pass concluded the run, or -1 to hand over
// to the chosen strategy.
int esbmc_parseoptionst::falsify_with_bounded_schedules(
  optionst &options,
  goto_functionst &goto_functions)
{
  const int max_cb = atoi(options.get_option("falsify-context-bound").c_str());
  if (max_cb == 0)
    return -1;

  if (max_cb < 0)
  {
    log_error("--falsify-context-bound ({}) cannot be negative.", max_cb);
    return 6;
  }

  // A round of the pre-pass is a base-case BMC run, so it composes only with a
  // verdict read off the base case. Under --forward-condition or
  // --inductive-step a SAT round means "unable to prove", not a violation;
  // --termination
  // inverts it further, since its markers make reaching an assert evidence that
  // the loop *does* terminate. A --multi-property round owns the property table
  // and would report the truncated pre-pass as the whole result, and the two
  // emission modes would dump their formulas once per bound.
  for (const char *incompatible :
       {"termination",
        "forward-condition",
        "inductive-step",
        "multi-property",
        "incremental-context-bound",
        "partial-order",
        "show-vcc",
        "smt-formula-only",
        "smt-formula-too"})
    if (options.get_bool_option(incompatible))
    {
      log_error(
        "--falsify-context-bound cannot be combined with --{}", incompatible);
      return 1;
    }

  // Each round reaches its own set of claims and a coverage run reports the
  // union, so the pre-pass would print a [Coverage] block per bound and fold
  // its truncated rounds into the figure the strategy reports.
  if (is_coverage)
  {
    log_warning("--falsify-context-bound is ignored on a coverage run");
    return -1;
  }

  const optionst::option_mapt saved = options.option_map;

  options.set_option("suppress-bounded-success", true);
  options.set_option("no-unwinding-assertions", true);
  // Without this the forced unwind bound cuts loops with no constraint at all
  // (symex_goto.cpp, loop_bound_exceeded), and paths that never satisfy the
  // exit condition would flow on into the code after the loop -- which is an
  // over-approximation, and would make a "violation" here not a violation.
  options.set_option("partial-loops", false);
  if (options.get_option("unwind").empty())
    options.set_option("unwind", "1");

  int result = -1;
  for (int cb = 1; cb <= max_cb; ++cb)
  {
    options.set_option("context-bound", std::to_string(cb));
    bmct bmc(goto_functions, options, context);
    log_progress("Falsifying with context bound {}", cb);

    const int res = do_bmc(bmc);
    if (res == P_SATISFIABLE)
    {
      result = 1;
      break;
    }
    // A solver failure says nothing about deeper bounds, and the strategy is
    // entitled to its own attempt, so stop the pre-pass rather than deepen.
    if (res != P_UNSATISFIABLE)
      break;
  }

  options.option_map = saved;
  return result;
}

int esbmc_parseoptionst::do_bmc(bmct &bmc)
{
  log_progress("Starting Bounded Model Checking");

  // Forward dead-store advisories (CWE-563) to bmc so they reach SARIF on both
  // the success and failure paths. Empty unless --dead-store-check is set.
  bmc.dead_store_advisories = dead_store_advisories;

  smt_resultt res;
  try
  {
    res = bmc.start_bmc();
  }
  catch (const inductive_step_disabled_exceptiont &e)
  {
    // Symex hit an IS-unsound construct (recursion, threads,
    // function-pointer call) and threw to short-circuit. Return
    // P_ERROR so the strategy layer drops to TV_UNKNOWN; the caller
    // also checks `disable-inductive-step` to suppress any verdict.
    log_status("Inductive step aborted: {}", e.reason);
    res = P_ERROR;
  }
  catch (const smtlib_convt::external_process_died &e)
  {
    // An external SMT solver process (an --smtlib solver, or a one-shot
    // backend's model solver) died or returned an unusable response past the
    // backend's own recovery — e.g. while a counterexample was being read out
    // via (get-value). Report a clean failure rather than let the exception
    // reach std::terminate.
    log_error("SMT solver process failed: {}", e.what());
    // A violation already found and printed is not retracted by a later
    // interleaving whose solver then died (--multi-property explores past the
    // first violation).
    res = goto_functionst::property_verdicts.has_violation() ? P_SATISFIABLE
                                                             : P_ERROR;
  }

#ifdef HAVE_SENDFILE_ESBMC
  if (bmc.options.get_bool_option("memstats"))
  {
    int fd = open("/proc/self/status", O_RDONLY);
    sendfile(2, fd, nullptr, 100000);
    close(fd);
  }
#endif

  return res;
}
