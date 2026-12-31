#include <stdexcept>
#include <functional>
#include <goto-programs/remove_exceptions.h>
#include <goto-programs/exception_typeid.h>
#include <goto-programs/destructor.h>
#include <goto-programs/exception_globals.h>
#include <goto-programs/goto_functions.h>

#include <util/base/filesystem.h>
#include <util/symtab/namespace.h>
#include <util/symtab/context.h>
#include <util/symtab/symbol.h>
#include <util/symtab/base_subobject.h>
#include <util/irep/migrate.h>
#include <util/expr/expr_util.h>
#include <util/irep/std_types.h>
#include <util/irep/std_expr.h>
#include <util/message/message.h>
#include <util/config/options.h>
#include <util/expr/type_byte_size.h>
#include <util/lang/c_types.h>
#include <irep2/irep2_utils.h>

#include <optional>
#include <sstream>
#include <tuple>

#include <algorithm>

namespace
{
const irep_idt ellipsis_id = "ellipsis";

bool is_pointer_catch(const irep_idt &type)
{
  return type.as_string().find("_ptr") != std::string::npos;
}

/// Maintain \p open_handlers across one instruction, reading the positional
/// CATCH push/pop nesting the same way collect() does: a CATCH with targets
/// opens a try region and carries its clause types, one without closes it.
static void track_open_handlers(
  goto_programt::const_targett it,
  std::vector<std::vector<irep_idt>> &open_handlers)
{
  if (it->type != CATCH)
    return;
  if (!it->targets.empty())
  {
    const code_cpp_catch2t &c = to_code_cpp_catch2t(it->code);
    open_handlers.emplace_back(
      c.exception_list.begin(), c.exception_list.end());
  }
  else if (!open_handlers.empty())
    open_handlers.pop_back();
}

/// Whether an enclosing handler in the same function catches this raise: an
/// ellipsis clause, or one naming a type on the throw's own chain (which runs
/// dynamic type first, then its bases). Such a raise cannot be the one that
/// escapes, so it must not narrow -- or clear -- the type's anchor: a
/// `try: raise ValueError / except ValueError` beside an escaping raise of the
/// same type otherwise reported at the caught line (#7433).
static bool locally_caught(
  const std::vector<std::vector<irep_idt>> &open_handlers,
  const std::vector<irep_idt> &chain)
{
  for (const std::vector<irep_idt> &clause : open_handlers)
    for (const irep_idt &h : clause)
      if (
        h == ellipsis_id ||
        std::find(chain.begin(), chain.end(), h) != chain.end())
        return true;
  return false;
}

/// One catch clause: its static type (or "ellipsis"), the instruction that
/// begins its handler, and — once lowered — the landing instruction the
/// dispatch branches to (which clears the in-flight flag before the body).
struct handlert
{
  irep_idt type;
  goto_programt::targett target;
  goto_programt::targett landing;
};

/// A try region recovered from the positional CATCH push/pop nesting.
struct regiont
{
  std::vector<handlert> handlers;
  goto_programt::targett push;
  goto_programt::targett pop;
  goto_programt::targett after_try;
  int parent;                      // enclosing region index, or -1
  goto_programt::targett dispatch; // landing pad throws/calls branch to
};

/// A throw or a may-throw call, tagged with the region whose try encloses it
/// (-1 = none → propagates straight to the function epilogue).
struct sitet
{
  goto_programt::targett insn;
  int region;
};

/// Lowers throw/catch to guarded control flow over the exception-state
/// globals (issue #5075). Whole-program, all-or-nothing, with correct
/// nested-try propagation (a throw is matched against its enclosing try chain
/// from the innermost outward). This is the only exception path; a program
/// outside the supported subset is reported as unsupported.
class exception_loweringt
{
public:
  exception_loweringt(
    contextt &context,
    const namespacet &ns,
    const std::set<irep_idt> &unreported,
    const std::vector<irep_idt> &checked)
    : context(context),
      ns(ns),
      unreported(unreported),
      checked(checked),
      registry(ns),
      thrown(mk_global(exception_globals::thrown_id)),
      type_id(mk_global(exception_globals::typeid_id)),
      value(mk_global(exception_globals::value_id)),
      uncaught_count(mk_global(exception_globals::uncaught_count_id)),
      terminate_reason(mk_global(exception_globals::terminate_reason_id)),
      site(mk_global(exception_globals::site_id))
  {
  }

  static std::set<irep_idt>
  reachable_functions(const goto_functionst &gf, const contextt &context)
  {
    return compute_entry_reachable(
      build_call_graph(gf), collect_address_taken(gf, context));
  }

  void run(goto_functionst &goto_functions)
  {
    // Turn dynamic_cast<T&> bad_cast intrinsics into ordinary THROWs first, so
    // every later step (may-throw, registry, dispatch) treats them uniformly.
    lower_bad_cast_calls(goto_functions);

    // The handled-exception stack (push/pop_handled, rethrow_current) only
    // matters for std::current_exception — it is what lets current_exception()
    // observe the exception being handled across nested catches. A program that
    // never captures the current exception does not need it, and instrumenting
    // every handler with OM calls would inflate path length for no benefit (and
    // is unsound to even link on a frontend without the C++ exception OM, e.g.
    // Python). So enable the helpers only when the handled stack is actually
    // needed — the program references __ESBMC_current_exception_raw or contains
    // a bare `throw;` — and their bodies are linked; otherwise the lowering
    // uses its inline re-raise fallback, and a plain throw/catch program (no
    // current_exception, no re-raise) pays no handled-stack overhead.
    if (
      program_calls(goto_functions, "c:@F@__ESBMC_current_exception_raw") ||
      program_has_bare_throw(goto_functions))
      for (const char *id :
           {exception_globals::push_handled_id,
            exception_globals::pop_handled_id,
            exception_globals::rethrow_current_id})
      {
        auto it = goto_functions.function_map.find(id);
        if (
          it != goto_functions.function_map.end() && it->second.body_available)
          available_helpers_.insert(id);
      }

    track_uncaught_ = program_reads_uncaught(goto_functions);

    const call_grapht call_graph = build_call_graph(goto_functions);
    const std::set<irep_idt> address_taken =
      collect_address_taken(goto_functions, context);
    may_throw = compute_may_throw(call_graph, address_taken);
    entry_reachable_ = compute_entry_reachable(call_graph, address_taken);

    // Single scan: teach the registry any exception hierarchy that lives only
    // in THROW exception_lists (the Python frontend's classes have no `tag-`
    // symbol). Concurrency is sound here: the exception-state globals are
    // thread-local (see create_exception_state_symbols), so each thread raises,
    // catches and clears its own in-flight exception independently.
    for (const auto &fn : goto_functions.function_map)
    {
      if (!fn.second.body_available)
        continue;
      // A dynamic exception specification's allowed types must each have an id
      // so the epilogue membership test (spec_guard) can reference them. The
      // specification is now function metadata, not a THROW_DECL instruction.
      if (
        fn.second.exception_spec.kind ==
        exception_specificationt::kindt::dynamic)
        for (const irep_idt &ty : fn.second.exception_spec.allowed_types)
          registry.register_chain({ty});
      const goto_programt::instructionst &body = fn.second.body.instructions;
      // Handler types of the try regions open at the current instruction,
      // recovered from the positional CATCH push/pop nesting the same way
      // collect() does.
      std::vector<std::vector<irep_idt>> open_handlers;
      for (auto it = body.begin(); it != body.end(); ++it)
      {
        track_open_handlers(it, open_handlers);
        if (it->type == THROW)
        {
          const code_cpp_throw2t &t = to_code_cpp_throw2t(it->code);
          if (!is_nil_expr(t.operand))
          {
            registry.register_chain(t.exception_list);
            const irep_idt &dyn = t.exception_list.front();
            record_thrown_type(fn.first, dyn);
            const locationt loc = raise_location(body, it);
            raise_location_[&*it] = loc;
            raise_site_id_[&*it] = record_throw_site(
              fn.first,
              fn.second.body.hide,
              dyn,
              loc,
              locally_caught(open_handlers, t.exception_list));
          }
        }
        else if (it->type == FUNCTION_CALL)
        {
          const code_function_call2t &c = to_code_function_call2t(it->code);
          if (is_symbol2t(c.function))
            direct_call_targets.insert(to_symbol2t(c.function).thename);
          collect_thread_entry(fn.first, c);
        }
      }
    }

    // A thread start routine that is also called directly (by name), or one
    // reached through a computed pointer, cannot get a sound per-function
    // uncaught-escape check (see the member comments): is_entry is a per-
    // function property, but the terminate-on-escape is only correct on the
    // thread-entry edge. Such a program is declined as unsupported (there is no
    // longer an imperative fallback — #5244 removed it), which avoids a missed
    // std::terminate (unresolved routine) or a spurious one (direct call).
    // Declining is sound: it never validates a buggy program. Residual gap
    // (sound, never a missed bug): a routine that is a clean &worker thread
    // entry but is *also* invoked through an indirect call elsewhere keeps
    // is_entry on that path too, so an exception the indirect caller would
    // catch is over-reported as a terminate. That needs call-site-sensitive
    // enforcement at the pthread trampoline, which is blocked until
    // thread-local state propagates across its indirect call. Only decline when
    // an exception can actually escape a thread. A concurrent program that
    // declares a noexcept spec but never throws or catches puts no exception in
    // flight, so the thread-entry uncaught-escape check is moot and the program
    // stays lowerable (lower_ip no-ops its exception-free bodies).
    if (program_throws_or_catches(goto_functions))
    {
      if (thread_entry_unresolved)
        return report_unsupported(
          goto_functions, "a thread with an unresolved start routine");
      for (const irep_idt &e : thread_entries)
        if (direct_call_targets.count(e))
          return report_unsupported(
            goto_functions,
            "a thread start routine that is also called directly");
    }

    // Whole-program, all-or-nothing: every participating function must be in
    // the supported subset, otherwise the program is reported as unsupported
    // (there is no longer a partial-lowering or imperative-dispatch fallback).
    for (auto &fn : goto_functions.function_map)
      if (fn.second.body_available && !program_supported(fn.second.body))
        return report_unsupported(
          goto_functions, unsupported_reason_, fn.first);

    // The uncaught-exception check is anchored at the program entry's epilogue.
    // __ESBMC_main is the universal whole-program entry (it runs static init,
    // then calls main / python_user_main), so an escaping exception always
    // reaches it. Without it (e.g. --function isolated verification) an
    // uncaught exception could be silently accepted, so report it as
    // unsupported.
    bool has_entry = false;
    for (const auto &fn : goto_functions.function_map)
      if (fn.first == "__ESBMC_main")
        has_entry = true;
    if (!has_entry)
      return report_unsupported(
        goto_functions, "no whole-program entry (--function verification)");

    for (auto &fn : goto_functions.function_map)
      if (fn.second.body_available)
        lower_ip(fn.second, fn.first);

    destroy_caught_objects(goto_functions);

    // The globals are created after the frontend builds __ESBMC_main's static
    // initialisation, so seed them at entry; otherwise symex does not track the
    // cross-frame writes that carry an exception out of a callee.
    auto entry = goto_functions.function_map.find("__ESBMC_main");
    if (
      entry != goto_functions.function_map.end() &&
      entry->second.body_available)
      init_globals(entry->second.body);
  }

  /// True if any function still has an exception construct to lower (a throw, a
  /// catch, or a dynamic exception specification). Drives the whole-pass no-op
  /// gate: a surviving THROW_DECL must still be lowered, so it counts here.
  static bool program_uses_exceptions(const goto_functionst &gf)
  {
    for (const auto &fn : gf.function_map)
      if (fn.second.body_available)
      {
        // A restrictive specification (noexcept / throw(...)) gets epilogue
        // enforcement, so the pass must run when one is present. (lower_ip
        // still no-ops on a body that cannot reach the epilogue with an
        // exception in flight — no throws, calls or catches.)
        if (fn.second.exception_spec.is_restrictive())
          return true;
        for (const auto &ins : fn.second.body.instructions)
          if (ins.type == THROW || ins.type == CATCH)
            return true;
      }
    return false;
  }

  /// True if a function belongs to a linked operational model / library rather
  /// than user code. The C++ exception OM (library/cpp/exception.cpp) itself
  /// uses throw/catch (std::terminate's try/catch, the rethrow helpers);
  /// linking it pulls those constructs into every program's context, but they
  /// are not *user* exception flow, so they must not count when deciding
  /// whether a concurrent program can escape an exception out of a thread.
  bool is_library_function(const irep_idt &name) const
  {
    const symbolt *s = ns.lookup(name);
    if (!s)
      return false;
    return file_operations::is_bundled_source(s->location.file().as_string());
  }

  /// True if *user* code contains a real throw or catch — i.e. a user exception
  /// can actually be put in flight (as opposed to merely declaring a noexcept /
  /// throw(...) spec, which program_uses_exceptions also counts, or the linked
  /// OM's own internal try/catch). The thread-entry decline below only matters
  /// when a user exception can escape a thread, so it is gated on this: a
  /// concurrent program that only declares a noexcept function, or only links
  /// the OM, but never itself throws/catches, stays lowerable.
  bool program_throws_or_catches(const goto_functionst &gf) const
  {
    for (const auto &fn : gf.function_map)
      if (fn.second.body_available && !is_library_function(fn.first))
        for (const auto &ins : fn.second.body.instructions)
          if (ins.type == THROW || ins.type == CATCH)
            return true;
    return false;
  }

  /// True if any function directly calls the named function symbol; with
  /// `reachable`, any function reachable from the entry.
  static bool program_calls(
    const goto_functionst &gf,
    const irep_idt &callee,
    const std::set<irep_idt> *reachable = nullptr)
  {
    for (const auto &fn : gf.function_map)
      if (
        fn.second.body_available && (!reachable || reachable->count(fn.first)))
        for (const auto &ins : fn.second.body.instructions)
          if (ins.type == FUNCTION_CALL)
          {
            const code_function_call2t &c = to_code_function_call2t(ins.code);
            if (
              is_symbol2t(c.function) &&
              to_symbol2t(c.function).thename == callee)
              return true;
          }
    return false;
  }

  /// True if any function contains a bare `throw;` (a THROW with no operand),
  /// which re-raises the exception being handled and so needs the handled
  /// stack.
  static bool program_has_bare_throw(const goto_functionst &gf)
  {
    for (const auto &fn : gf.function_map)
      if (fn.second.body_available)
        for (const auto &ins : fn.second.body.instructions)
          if (
            ins.type == THROW &&
            is_nil_expr(to_code_cpp_throw2t(ins.code).operand))
            return true;
    return false;
  }

  /// True if any function calls std::uncaught_exception or uncaught_exceptions
  /// (matched by name to stay robust to overload mangling) — the only readers
  /// of the uncaught count, so the count is maintained only when one is
  /// present.
  static bool program_reads_uncaught(const goto_functionst &gf)
  {
    for (const auto &fn : gf.function_map)
      if (fn.second.body_available)
        for (const auto &ins : fn.second.body.instructions)
          if (ins.type == FUNCTION_CALL)
          {
            const code_function_call2t &c = to_code_function_call2t(ins.code);
            if (
              is_symbol2t(c.function) &&
              id2string(to_symbol2t(c.function).thename)
                  .find("uncaught_exception") != std::string::npos)
              return true;
          }
    return false;
  }

  /// The pass cannot lower this program. Lowering is the only exception path
  /// (the legacy imperative path was removed once the lowered subset covered
  /// the corpus, #5075), so an exception-using program the pass declines is
  /// reported as a hard error rather than silently miscompiled. A program with
  /// no exception construct is silent: the pass is a no-op for it, so a
  /// decline that does not touch exceptions (e.g. a concurrent but
  /// exception-free program) returns without complaint.
  void report_unsupported(
    const goto_functionst &gf,
    const std::string &why,
    const irep_idt &fn = irep_idt())
  {
    if (!program_uses_exceptions(gf))
      return;
    // Throw the ESBMC fatal-error idiom (a std::string caught by
    // process_goto_program), which logs the message and stops verification
    // cleanly — rather than abort()/SIGABRT, which reads as an internal crash.
    std::string msg = "exception lowering: cannot lower " + why;
    if (!fn.empty())
      msg += " in '" + id2string(fn) + "'";
    throw std::runtime_error(msg);
  }

  void init_globals(goto_programt &body)
  {
    auto front = body.instructions.begin();
    auto seed = [&](const expr2tc &g) {
      auto n = body.insert(front);
      n->make_assignment();
      n->code = code_assign2tc(g, gen_zero(g->type));
      if (front != body.instructions.end())
      {
        n->location = front->location;
        n->function = front->function;
      }
    };
    seed(thrown);
    seed(type_id);
    seed(value);
    seed(terminate_reason);
    for (const expr2tc &count : handler_counts_)
      seed(count);
    body.update();
  }

private:
  contextt &context;
  const namespacet &ns;
  const std::set<irep_idt> &unreported;
  const std::vector<irep_idt> &checked;
  exception_typeidt registry;
  expr2tc thrown, type_id, value, uncaught_count, terminate_reason, site;
  std::set<irep_idt> may_throw;
  // Handled-stack OM helpers whose body is linked (set in run()); a call is
  // emitted only for these, else the lowering uses its inline fallback.
  std::set<irep_idt> available_helpers_;
  // Whether to maintain $esbmc_exc_uncaught_count (set in run()): only when the
  // program reads it via std::uncaught_exception(s); otherwise the ++/-- at
  // throws and handlers is pure overhead, so it is skipped (pay-per-use).
  bool track_uncaught_ = false;
  // Functions passed as the start routine to pthread_create: each is a thread
  // entry, so an exception escaping it is uncaught for that thread (terminate).
  std::set<irep_idt> thread_entries;
  // Symbols that appear as a direct (by-name) call target anywhere. A thread
  // entry that is *also* called directly cannot be marked is_entry soundly (the
  // terminate at its epilogue would wrongly fire on the direct-call path), so
  // such a program is declined; this records the candidates for that check.
  std::set<irep_idt> direct_call_targets;
  // A pthread_create whose start routine is a computed/unresolved pointer: its
  // thread cannot get the uncaught-escape check, so decline rather than miss
  // it silently.
  bool thread_entry_unresolved = false;
  unsigned storage_counter = 0;
  unsigned unwind_save_counter = 0;
  // Every exception-object slot make_exception_storage created, with the
  // exception id of the type thrown into it.
  struct exception_slott
  {
    expr2tc object;
    irep_idt type;
    // Whether the slot holds the thrown object itself rather than a bitwise
    // copy of one that is destroyed or lives on elsewhere.
    bool owned;
  };
  std::vector<exception_slott> storage_;
  // Each handler's caught marker: the landing's binding of it, and the type
  // the handler catches.
  struct caught_markert
  {
    goto_programt *body;
    goto_programt::targett bind;
    irep_idt type;
  };
  std::map<irep_idt, caught_markert> caught_markers_;
  // Per-slot count of the handlers active for the object in it, seeded at
  // entry.
  std::vector<expr2tc> handler_counts_;
  // Dynamic types of every real (operand-carrying) throw in the program, in
  // first-seen order. Used to partition the entry-epilogue uncaught-exception
  // property by type so the verdict names the escaping exception. This is the
  // small, exact set of types that can be in flight — unlike the registry's
  // name_to_id, which the exception_typeidt constructor seeds from *every* type
  // symbol, not just exception types.
  std::vector<irep_idt> thrown_dynamic_types_;
  // The subset raised in at least one function of entry_reachable_.
  std::set<irep_idt> reachable_thrown_types_;
  /// One statement a type is raised from, and the id the lowering stamps on the
  /// exception state there.
  struct throw_sitet
  {
    unsigned id;
    locationt loc;
  };

  /// Per exception type, the distinct statements its attributable raises come
  /// from, in first-seen order and deduplicated by file:line. One entry means
  /// the type has a single raise site and the property can name it outright;
  /// several mean the property is partitioned per site (issue #7769).
  std::map<irep_idt, std::vector<throw_sitet>> type_throw_sites_;
  /// Site id assigned to each accepted (type, file:line), so a second raise on
  /// the same statement reuses it. Ids start at 1; 0 is unattributed.
  std::map<std::tuple<irep_idt, irep_idt, irep_idt>, unsigned> site_ids_;
  unsigned next_site_id_ = exception_globals::unattributed_site + 1;
  /// Site id to assign at each throw, resolved by the pre-lowering scan.
  /// A throw the scan rejected is absent and assigns the unattributed id, which
  /// only the residual check matches.
  std::map<const goto_programt::instructiont *, unsigned> raise_site_id_;
  // Functions reachable from the whole-program entry; a raise anywhere else
  // cannot happen, so it must not name the property (see record_throw_site).
  std::set<irep_idt> entry_reachable_;
  // Each throw's resolved source location, taken before any lowering runs.
  // wire_throw stamps it on the instructions it inserts after the throw, so
  // resolving it there instead would let a later throw's backward walk stop on
  // an earlier throw's lowering and inherit its line.
  std::map<const goto_programt::instructiont *, locationt> raise_location_;

  /// Whether \p loc can place a report. Not is_nil(): a synthesized
  /// instruction is left with an empty-but-not-nil location, which is not nil
  /// yet names no file, so it places nothing.
  static bool is_located(const locationt &loc)
  {
    return !loc.get_file().empty();
  }

  /// The source location of the raise at \p it: its own, or — for a
  /// frontend-synthesized throw that carries none, as the Python bounds and
  /// zero-division guards do — that of the nearest preceding located
  /// instruction, which is the guard that decided to raise.
  static locationt raise_location(
    const goto_programt::instructionst &body,
    goto_programt::const_targett it)
  {
    for (; it != body.begin(); --it)
      if (is_located(it->location))
        return it->location;
    return body.begin()->location;
  }

  /// Records \p type, the dynamic type of a raise in \p fn, for the typed
  /// uncaught-exception partition, keeping first-seen order without duplicates.
  void record_thrown_type(const irep_idt &fn, const irep_idt &type)
  {
    if (
      std::find(
        thrown_dynamic_types_.begin(), thrown_dynamic_types_.end(), type) ==
      thrown_dynamic_types_.end())
      thrown_dynamic_types_.push_back(type);
    if (entry_reachable_.count(fn))
      reachable_thrown_types_.insert(type);
  }

  /// Records the raise of \p type at \p loc, in function \p fn, and returns the
  /// site id the lowering must stamp on the exception state there. Raises that
  /// share a file:line share an id, so a statement raising the same type twice
  /// yields one property rather than two identical ones.
  ///
  /// Only a raise that can run and that the user can act on may name the
  /// property. A raise in an unreachable function never happens (the Python
  /// frontend defines a builtin model per program whether or not it is called),
  /// and one in library code points where the user cannot act, so a type raised
  /// only there (std::bad_alloc) keeps the whole-program anchor. \p hidden
  /// covers what \ref is_bundled_source cannot: the Python operational models
  /// are stamped with the *user's* filename and their own line numbers, so
  /// nothing in the location distinguishes them.
  ///
  /// \p caught marks a raise an enclosing handler in the same function takes,
  /// which therefore cannot be the escaping one (see \ref locally_caught).
  ///
  /// A rejected raise gets \ref exception_globals::unattributed_site, which no
  /// per-site property matches; the per-type residual in \ref
  /// emit_uncaught_checks is what covers it. Dropping it from the partition
  /// without that residual would let such an exception escape unchecked.
  unsigned record_throw_site(
    const irep_idt &fn,
    bool hidden,
    const irep_idt &type,
    const locationt &loc,
    bool caught)
  {
    if (
      hidden || caught || !entry_reachable_.count(fn) || !is_located(loc) ||
      file_operations::is_bundled_source(loc.get_file().as_string()))
      return exception_globals::unattributed_site;

    auto key = std::make_tuple(type, loc.get_file(), loc.get_line());
    auto [it, fresh] = site_ids_.emplace(key, next_site_id_);
    std::vector<throw_sitet> &sites = type_throw_sites_[type];
    if (fresh)
    {
      ++next_site_id_;
      sites.push_back({it->second, loc});
      return it->second;
    }
    // Keep only what the raises on this statement agree on, so the location
    // never asserts a position that belongs to just one of them (the Python
    // frontend copies a callee's guard into its caller).
    for (throw_sitet &site : sites)
      if (site.id == it->second)
      {
        if (site.loc.get_column() != loc.get_column())
          site.loc.set_column(irep_idt());
        if (site.loc.get_function() != loc.get_function())
          site.loc.set_function(irep_idt());
      }
    return it->second;
  }

  /// The statements \p type is raised from that a property may name, empty when
  /// none qualified (every raise hidden, unreachable or locally caught).
  const std::vector<throw_sitet> &throw_sites(const irep_idt &type) const
  {
    static const std::vector<throw_sitet> none;
    auto it = type_throw_sites_.find(type);
    return it != type_throw_sites_.end() ? it->second : none;
  }

  /// The site id recorded for the throw at \p thr. A throw this pass
  /// synthesized was never scanned, so it is unattributed.
  unsigned resolved_site_id(goto_programt::const_targett thr) const
  {
    auto it = raise_site_id_.find(&*thr);
    return it != raise_site_id_.end() ? it->second
                                      : exception_globals::unattributed_site;
  }

  /// The location recorded for the throw at \p thr by the pre-lowering scan.
  /// A throw the scan did not see (one this pass synthesized) keeps its own.
  locationt resolved_raise_location(goto_programt::const_targett thr) const
  {
    auto it = raise_location_.find(&*thr);
    return it != raise_location_.end() ? it->second : thr->location;
  }

  expr2tc mk_global(const char *id)
  {
    const symbolt *s = ns.lookup(irep_idt(id));
    assert(s && "exception-state globals must be created before lowering");
    return symbol2tc(migrate_symbol_type(*s), s->id);
  }

  /// Assignment code stepping the per-thread uncaught-exception count: +1 at a
  /// throw/rethrow (the exception becomes uncaught) and -1 when a handler is
  /// entered (it stops being uncaught). Backs std::uncaught_exception(s),
  /// [except.uncaught].
  expr2tc adjust_uncaught(int delta)
  {
    const type2tc &t = uncaught_count->type;
    expr2tc one = constant_int2tc(t, BigInt(1));
    expr2tc rhs = delta > 0 ? add2tc(t, uncaught_count, one)
                            : sub2tc(t, uncaught_count, one);
    return code_assign2tc(uncaught_count, rhs);
  }

  expr2tc make_c_helper_call(const irep_idt &id)
  {
    // Only emit the call when the helper's body is actually linked (see
    // available_helpers_); otherwise the caller falls back to inline lowering.
    if (!available_helpers_.count(id))
      return expr2tc();
    const symbolt *h = ns.lookup(id);
    if (!h)
      return expr2tc();
    code_function_callt fc;
    fc.function() = symbol_exprt(h->id, h->get_type());
    expr2tc call;
    migrate_expr(fc, call);
    return call;
  }

  /// If @p call is a pthread_create, record its start-routine argument (the
  /// 3rd) as a thread entry, so lower_ip enforces the uncaught-escape terminate
  /// at that function's epilogue. The argument is `&worker`, possibly under
  /// typecasts; peel them to the underlying function symbol. A computed
  /// (unresolvable) routine sets thread_entry_unresolved so run() declines the
  /// program rather than silently miss its uncaught-escape check.
  ///
  /// Only a call the entry can reach starts a thread, so @p caller gates the
  /// scan: std::thread's operational model hands pthread_create its own `f`
  /// parameter, and scanning unreachable bodies reported an unresolved routine
  /// for any program that merely includes <thread> and uses exceptions (#7644).
  void
  collect_thread_entry(const irep_idt &caller, const code_function_call2t &call)
  {
    if (
      !entry_reachable_.count(caller) || !is_symbol2t(call.function) ||
      id2string(to_symbol2t(call.function).thename).find("pthread_create") ==
        std::string::npos ||
      call.operands.size() < 3)
      return;

    expr2tc rtn = call.operands[2];
    while (is_typecast2t(rtn))
      rtn = to_typecast2t(rtn).from;
    if (is_address_of2t(rtn))
      rtn = to_address_of2t(rtn).ptr_obj;
    // Only a direct &function resolves to a code-typed symbol; a function-
    // pointer variable (is_symbol2t but pointer-typed) is a computed routine.
    if (is_symbol2t(rtn) && is_code_type(rtn->type))
      thread_entries.insert(to_symbol2t(rtn).thename);
    else
      thread_entry_unresolved = true;
  }

  /// A fresh static-lifetime slot to hold a copy of a thrown object, so it
  /// outlives the throwing frame (the imperative path's symex_throw::thrown_obj
  /// analogue). One slot per throw site; a single exception is in flight at a
  /// time, so reuse across non-recursive throws is safe.
  expr2tc make_exception_storage(
    const type2tc &obj_type,
    const irep_idt &exception_id,
    bool owned = false)
  {
    const std::string id =
      "c:@__ESBMC_exc_obj$" + std::to_string(storage_counter++);
    symbolt sym;
    sym.id = id;
    sym.name = id;
    sym.mode = "C";
    typet t1 = migrate_type_back(obj_type);
    sym.set_type(t1);
    sym.set_value(gen_zero(t1));
    sym.lvalue = true;
    sym.static_lifetime = true;
    sym.file_local = false;
    sym.is_thread_local = true;
    context.move_symbol_to_context(sym);
    storage_.push_back(
      {symbol2tc(obj_type, irep_idt(id)), exception_id, owned});
    return storage_.back().object;
  }

  // ---- bad_cast lowering -------------------------------------------------

  /// THROW code for a synthesized std::bad_cast (operand + exception_list =
  /// dynamic type and its bases), or nil if the <typeinfo> model's class is not
  /// in the symbol table. (This is the lowered replacement for the former
  /// goto_symext::symex_throw_bad_cast synthesis.) The tag is elaborated
  /// ("class std::bad_cast") on newer Clang/LLVM, un-elaborated on older, so
  /// try both. Built once and reused across call sites (a single exception is
  /// in flight at a time).
  expr2tc build_bad_cast_throw()
  {
    const symbolt *sym = ns.lookup("tag-std::bad_cast");
    if (!sym)
      sym = ns.lookup("tag-class std::bad_cast");
    if (!sym)
      return expr2tc();

    std::vector<irep_idt> exception_list;
    const std::string tag = id2string(sym->id);
    exception_list.emplace_back(tag.substr(4)); // strip "tag-"
    if (is_struct_type(migrate_symbol_type(*sym)))
    {
      const struct_typet &st = to_struct_type(sym->get_type());
      const exprt &bases = static_cast<const exprt &>(st.find("bases"));
      if (bases.is_not_nil())
        for (const auto &base : bases.get_sub())
          exception_list.emplace_back(id2string(base.id()).substr(4));
    }

    // A static slot holds the thrown bad_cast object (its state is irrelevant —
    // only its type identity and address matter to the handler).
    expr2tc operand =
      make_exception_storage(migrate_symbol_type(*sym), exception_list.front());
    return code_cpp_throw2tc(operand, exception_list);
  }

  /// Replace each __ESBMC_throw_bad_cast() call — the bodyless intrinsic a
  /// failing dynamic_cast<T&> lowers to — so the rest of the pass never sees
  /// the call. The frontend guards it with the cast-failed condition
  /// (`if (!vptr_matches) __ESBMC_throw_bad_cast();`), so the replacement
  /// inherits that guard. When std::bad_cast is resolvable it becomes the
  /// equivalent THROW (lowered like any other throw, so a surrounding handler
  /// can catch it). When it is not (no <typeinfo>), there is no exception
  /// object to throw, so it becomes an ASSERT(false): a failing reference cast
  /// with no RTTI model is std::terminate, hence a verification error at that
  /// point — a cast that always succeeds leaves the assertion unreachable.
  void lower_bad_cast_calls(goto_functionst &goto_functions)
  {
    expr2tc bad_cast_throw = build_bad_cast_throw();

    for (auto &fn : goto_functions.function_map)
    {
      if (!fn.second.body_available)
        continue;
      for (auto &ins : fn.second.body.instructions)
      {
        if (ins.type != FUNCTION_CALL)
          continue;
        const code_function_call2t &c = to_code_function_call2t(ins.code);
        if (
          !is_symbol2t(c.function) ||
          to_symbol2t(c.function).thename != "c:@F@__ESBMC_throw_bad_cast")
          continue;

        if (!is_nil_expr(bad_cast_throw))
        {
          // make_throw() preserves location/function (clear() leaves them).
          ins.make_throw();
          ins.code = bad_cast_throw;
        }
        else
        {
          ins.make_assertion(gen_false_expr());
          ins.location.property("assertion");
          ins.location.comment("dynamic_cast<T&> failed: std::bad_cast");
        }
      }
    }
  }

  // ---- may-throw analysis ------------------------------------------------

  /// Every function whose address the program takes, whether in a function
  /// body or in a static initialiser -- a virtual table is the latter. A call
  /// through a pointer can only land on one of these, so it needs exception
  /// propagation only when one of them may throw. Treating *every* indirect
  /// call as possibly-throwing instead costs a branch at each one: a C++
  /// program whose only indirect calls are the virtual sink of <ostream> then
  /// grows exception-propagation branches around every `cout << x`.
  static std::set<irep_idt>
  collect_address_taken(const goto_functionst &gf, const contextt &context)
  {
    std::set<irep_idt> taken;

    std::function<void(const expr2tc &)> scan = [&](const expr2tc &e) {
      if (is_nil_expr(e))
        return;
      if (is_address_of2t(e))
      {
        const expr2tc &obj = to_address_of2t(e).ptr_obj;
        if (is_symbol2t(obj) && is_code_type(obj->type))
          taken.insert(to_symbol2t(obj).thename);
      }
      e->foreach_operand(scan);
    };

    for (const auto &fn : gf.function_map)
      if (fn.second.body_available)
        for (const auto &ins : fn.second.body.instructions)
        {
          scan(ins.code);
          scan(ins.guard);
        }

    // Virtual tables live in the symbol table, not in any body: without this
    // the set would miss every virtual method and the result would be unsound.
    context.foreach_operand(
      [&scan](const symbolt &s) { scan(s.get_value2()); });

    return taken;
  }

  /// The direct call graph, the functions that raise directly, and the ones
  /// that call through a pointer. Built once and shared by the may-throw
  /// fixpoint and the entry-reachability walk.
  struct call_grapht
  {
    std::set<irep_idt> raises;
    std::map<irep_idt, std::set<irep_idt>> callees;
    std::set<irep_idt> indirect_callers;
  };

  static call_grapht build_call_graph(const goto_functionst &gf)
  {
    call_grapht cg;
    for (const auto &fn : gf.function_map)
    {
      if (!fn.second.body_available)
        continue;
      for (const auto &ins : fn.second.body.instructions)
      {
        if (ins.type == THROW)
          cg.raises.insert(fn.first);
        else if (ins.type == FUNCTION_CALL)
        {
          const code_function_call2t &c = to_code_function_call2t(ins.code);
          if (!is_symbol2t(c.function))
          {
            cg.indirect_callers.insert(fn.first);
            continue;
          }
          const irep_idt callee = to_symbol2t(c.function).thename;
          if (
            id2string(callee).find("__ESBMC_rethrow_exception_raw") !=
            std::string::npos)
            cg.raises.insert(fn.first);
          else
            cg.callees[fn.first].insert(callee);
        }
      }
    }
    return cg;
  }

  /// Functions reachable from the whole-program entry over the direct call
  /// graph, seeded also with every address-taken function. Over-approximate by
  /// design: keeping a function that is really unreachable only makes a
  /// throw-site location less specific, while dropping a reachable one would
  /// attribute the uncaught-exception property to the wrong raise. Seeding the
  /// address-taken set unconditionally is what makes that direction safe — a
  /// function entered only through a pointer handed to a bodyless spawn
  /// primitive (__ESBMC_spawn_thread, pthread_create) is reached by no call
  /// this graph can see.
  static std::set<irep_idt> compute_entry_reachable(
    const call_grapht &cg,
    const std::set<irep_idt> &address_taken)
  {
    std::set<irep_idt> reachable;
    std::vector<irep_idt> work(address_taken.begin(), address_taken.end());
    work.push_back(irep_idt("__ESBMC_main"));
    while (!work.empty())
    {
      const irep_idt fn = work.back();
      work.pop_back();
      if (!reachable.insert(fn).second)
        continue;
      if (auto it = cg.callees.find(fn); it != cg.callees.end())
        work.insert(work.end(), it->second.begin(), it->second.end());
    }
    return reachable;
  }

  static std::set<irep_idt> compute_may_throw(
    const call_grapht &cg,
    const std::set<irep_idt> &address_taken)
  {
    std::set<irep_idt> may = cg.raises;
    std::set<irep_idt> indirect_callers = cg.indirect_callers;

    // An indirect call reaches only an address-taken function, so it forces
    // exception propagation on its caller exactly when one of those may throw.
    // That is a fixpoint of its own: resolving it can put a new function in
    // `may`, which may in turn be address-taken.
    for (bool changed = true; changed;)
    {
      changed = false;
      for (const auto &[caller, cs] : cg.callees)
        if (!may.count(caller))
          for (const irep_idt &callee : cs)
            if (may.count(callee))
            {
              may.insert(caller);
              changed = true;
              break;
            }

      if (!indirect_callers.empty())
        for (const irep_idt &fn : address_taken)
          if (may.count(fn))
          {
            for (const irep_idt &caller : indirect_callers)
              changed |= may.insert(caller).second;
            indirect_callers.clear();
            break;
          }
    }
    return may;
  }

  // ---- per-function lowering ---------------------------------------------

  /// Whole-program gate: is every exception construct in this function within
  /// the supported subset (reference catches of registered class types, throws
  /// of registered objects or rethrows, balanced CATCH push/pop nesting)?
  /// Read-only.
  /// Set when program_supported declines, naming the construct for the
  /// unsupported-program diagnostic (report_unsupported).
  std::string unsupported_reason_;

  bool unsupported(const char *why)
  {
    unsupported_reason_ = why;
    return false;
  }

  bool program_supported(goto_programt &body)
  {
    const auto end = body.instructions.end();
    int depth = 0;
    for (auto it = body.instructions.begin(); it != end; ++it)
    {
      // Exception specifications (noexcept / throw(T...) / throw()) are
      // function metadata enforced at the epilogue (see lower_ip), so they
      // never force fallback here; this scan only rejects unsupported
      // catch/throw shapes.
      if (it->type == CATCH && !it->targets.empty())
      {
        const code_cpp_catch2t &c = to_code_cpp_catch2t(it->code);
        if (c.exception_list.size() != it->targets.size())
          return unsupported("a malformed catch clause");
        auto type_it = c.exception_list.begin();
        for (auto tgt : it->targets)
        {
          const irep_idt &ty = *type_it++;
          if (ty == ellipsis_id)
            continue;
          // Reference, value and pointer (`_ptr`) catches are all bindable, as
          // long as the handler is the expected DECL + binding-ASSIGN pair. The
          // catch type need not be registered: an unregistered type is one no
          // throw can match, so its guard is simply false (a dead handler).
          if (!is_code_decl2t(tgt->code))
            return unsupported("an unsupported handler shape");
          auto bind = binding_of(tgt, end);
          if (bind == end || !binds_catch_parameter(*tgt, *bind))
            return unsupported(
              "a value catch without a copy binding (e.g. catching "
              "std::bad_exception by value)");
        }
        ++depth;
      }
      else if (it->type == CATCH)
      {
        // pop: build_dispatch anchors the region's dispatch block on the
        // skip-handlers GOTO that normally follows. When every handler is empty
        // (e.g. `catch (...) {}`) the frontend elides that GOTO since it would
        // jump to the pop's own fall-through; insert_elided_skip_gotos restores
        // it before lowering, so a pop not followed by a GOTO is supported. An
        // unmatched pop (depth == 0) or trailing pop (nx == end) is malformed.
        if (depth == 0 || std::next(it) == end)
          return unsupported("an unmatched or trailing CATCH pop");
        --depth;
      }
      else if (it->type == THROW)
      {
        const code_cpp_throw2t &t = to_code_cpp_throw2t(it->code);
        if (is_nil_expr(t.operand))
          continue; // rethrow
        if (
          t.exception_list.empty() ||
          !registry.is_registered(t.exception_list.front()))
          return unsupported("a throw of an unsupported type");
      }
      // A __ESBMC_throw_bad_cast() call cannot reach here: lower_bad_cast_calls
      // (run before this check) rewrites every such call to a THROW or an
      // ASSERT(false), so a failing dynamic_cast<T&> is always lowered.
    }
    // depth > 0 means some try's empty-CATCH pop was pruned by
    // remove_unreachable (its body cannot complete normally). Such unclosed
    // pushes are accepted: lower_ip's rebalance_removed_pops re-inserts the
    // synthetic pop before lowering. depth < 0 (an unmatched pop) is already
    // rejected above.
    return depth >= 0;
  }

  /// `remove_unreachable` runs before this pass and prunes the empty CATCH pop
  /// and skip-GOTO of a try whose body cannot complete normally — the common
  /// Python idiom `try: <raises>; assert False; except E: ...`, where the
  /// model- or user-raised throw makes the fall-through dead. That leaves the
  /// CATCH push unbalanced, which the region recovery cannot pair. Re-insert a
  /// synthetic pop + skip-GOTO immediately before each unclosed push's first
  /// handler, restoring the balanced shape collect()/build_dispatch expect. The
  /// skip-GOTO sits on the (now infeasible, hence pruned) normal-completion
  /// path, so its target is immaterial; the function's END_FUNCTION is a valid
  /// choice. Called only when the whole program is supported, so it never
  /// perturbs a body that falls back to the imperative path.
  void rebalance_removed_pops(goto_programt &body)
  {
    const auto end = body.instructions.end();
    // The try body ends at the first handler in program order; that is where
    // a removed pop belonged.
    auto first_handler = [&end](goto_programt::targett push) {
      for (auto it = std::next(push); it != end; ++it)
        if (
          std::find(push->targets.begin(), push->targets.end(), it) !=
          push->targets.end())
          return it;
      return end;
    };

    using try_bodyt = std::pair<goto_programt::targett, goto_programt::targett>;
    std::vector<try_bodyt> open, unclosed; // push and its first handler
    for (auto it = body.instructions.begin(); it != end; ++it)
    {
      // Reaching the innermost open try's handler means its pop was removed.
      // Close it here, or the pop of an enclosing try that is still there
      // closes it instead, and a raise in its handler re-enters its own
      // dispatch (a try body ending in `return`, #13714).
      while (!open.empty() && open.back().second == it)
      {
        unclosed.push_back(open.back());
        open.pop_back();
      }
      if (it->type != CATCH)
        continue;
      if (!it->targets.empty())
        open.emplace_back(it, first_handler(it));
      else if (!open.empty())
        open.pop_back();
    }
    unclosed.insert(unclosed.end(), open.begin(), open.end());
    if (unclosed.empty())
      return;

    auto end_fn = std::prev(end); // END_FUNCTION
    for (const auto &[push, first] : unclosed)
    {
      assert(first != end && "CATCH push with no reachable handler");

      auto pop = body.insert(first); // synthetic empty-CATCH pop
      pop->type = CATCH;
      pop->location = push->location;
      pop->function = push->function;
      auto skip = body.insert(first); // skip-handlers GOTO (dead path)
      skip->make_goto(end_fn);
      skip->location = push->location;
      skip->function = push->function;
    }
    body.update();
  }

  /// A try whose handlers are all empty (e.g. `catch (...) {}`) has its
  /// skip-handlers GOTO elided by the frontend: the jump would target the
  /// instruction immediately after the pop, so it is a no-op and is dropped,
  /// leaving the pop directly followed by the first handler. build_dispatch
  /// anchors each region's dispatch block on that GOTO (placed just after it so
  /// normal completion bypasses dispatch), so restore the canonical shape by
  /// re-inserting `GOTO <next>` after any pop that lacks it. The jump targets
  /// the pop's own fall-through, so it is behaviour-neutral on every path.
  void insert_elided_skip_gotos(goto_programt &body)
  {
    const auto end = body.instructions.end();
    for (auto it = body.instructions.begin(); it != end; ++it)
    {
      if (it->type != CATCH || !it->targets.empty())
        continue; // not a pop
      auto nx = std::next(it);
      if (nx == end || nx->type == GOTO)
        continue; // skip-handlers GOTO already present
      auto skip = body.insert(nx);
      skip->make_goto(nx);
      skip->location = it->location;
      skip->function = it->function;
    }
  }

  /// Recover the region tree, throw sites, and may-throw call sites (each with
  /// its enclosing try region).
  void collect(
    goto_programt &body,
    std::vector<regiont> &regions,
    std::vector<sitet> &throws,
    std::vector<sitet> &calls)
  {
    std::vector<int> open;
    for (auto it = body.instructions.begin(); it != body.instructions.end();
         ++it)
    {
      const int here = open.empty() ? -1 : open.back();
      switch (it->type)
      {
      case CATCH:
        if (!it->targets.empty())
        {
          const code_cpp_catch2t &c = to_code_cpp_catch2t(it->code);
          regiont r;
          r.push = it;
          r.parent = here;
          auto type_it = c.exception_list.begin();
          for (auto tgt : it->targets)
            r.handlers.push_back({*type_it++, tgt, {}});
          regions.push_back(std::move(r));
          open.push_back((int)regions.size() - 1);
        }
        else
        {
          regions[open.back()].pop = it;
          auto skip = std::next(it);
          assert(skip != body.instructions.end() && skip->type == GOTO);
          assert(!skip->targets.empty());
          regions[open.back()].after_try = *skip->targets.begin();
          open.pop_back();
        }
        break;

      case THROW:
        throws.push_back({it, here});
        break;

      case FUNCTION_CALL:
      {
        // Guard after any call that may leave an exception in flight: a known
        // may-throw callee, or an indirect call whose target we cannot resolve
        // (so it must be assumed to throw — dropping the guard would silently
        // lose the exception).
        const code_function_call2t &c = to_code_function_call2t(it->code);
        if (
          !is_symbol2t(c.function) ||
          may_throw.count(to_symbol2t(c.function).thename))
          calls.push_back({it, here});
        break;
      }

      default:
        break;
      }
    }
  }

  /// The landing a propagating exception in @p region branches to: that
  /// region's dispatch block, or the function epilogue at the outermost level.
  goto_programt::targett target_for(
    const std::vector<regiont> &regions,
    int region,
    goto_programt::targett epilogue)
  {
    return region == -1 ? epilogue : regions[region].dispatch;
  }

  void lower_ip(goto_functiont &function, const irep_idt &fn_id)
  {
    goto_programt &body = function.body;
    rebalance_removed_pops(body);
    insert_elided_skip_gotos(body);

    std::vector<regiont> regions;
    std::vector<sitet> throws, calls;
    collect(body, regions, throws, calls);

    // The function's exception specification is now metadata on the function
    // (replacing the old THROW_DECL instructions): non_throwing for noexcept,
    // dynamic for throw(T...) / throw() with `allowed_types` the listed types.
    const exception_specificationt &spec = function.exception_spec;

    if (regions.empty() && throws.empty() && calls.empty())
      return;

    // A skip just before END_FUNCTION: a propagating exception lands here and
    // falls through to the return, carrying __ESBMC_exc_thrown to the caller.
    auto epilogue = make_epilogue(body);

    for (regiont &r : regions)
      for (handlert &h : r.handlers)
        h.landing = make_landing(body, h);

    build_dispatch(body, regions, epilogue);
    build_handled_stack(body, regions);

    for (const sitet &s : throws)
      wire_throw(body, s.insn, target_for(regions, s.region, epilogue));
    for (const sitet &s : calls)
      wire_call(body, s.insn, target_for(regions, s.region, epilogue));

    for (regiont &r : regions)
    {
      r.push->make_skip();
      r.pop->make_skip();
    }

    // Enforce the function's exception specification at the epilogue, where an
    // exception still in flight is about to escape. A locally-caught throw
    // clears `thrown`, so this fires only on a genuine escape.
    //  - main / __ESBMC_main: any escape is uncaught (covers static-init throws
    //    from global constructors) → std::terminate.
    //  - a thread start routine (passed to pthread_create): an exception
    //    escaping it is uncaught for that thread → std::terminate
    //    ([except.terminate]). Checked at the routine's own epilogue, where it
    //    set `thrown`, rather than relying on cross-frame propagation out
    //    through the pthread trampoline.
    //  - noexcept: an escape calls std::terminate ([except.spec]).
    //  - throw(T...) / throw(): a disallowed escape runs std::unexpected and is
    //    re-checked (build_dynamic_spec_check), matching the imperative path
    //    (which models the unexpected-handler dispatch and its recovery).
    // A locally-caught throw clears `thrown`, so these fire only on a genuine
    // escape (terminate iff an exception is still in flight). Match `main` by
    // its bare id too (extern "C"/clang-c entry), mirroring
    // goto_convert_functions.cpp.
    const bool is_entry =
      fn_id == "c:@F@main" || id2string(fn_id).rfind("c:@F@main#", 0) == 0 ||
      fn_id == "__ESBMC_main" || thread_entries.count(fn_id);

    if (spec.kind == exception_specificationt::kindt::dynamic)
      build_dynamic_spec_check(body, epilogue, spec.allowed_types, is_entry);
    else if (is_entry)
      // Any escape at the whole-program entry is uncaught; partition the
      // property by the escaping type so the verdict names it.
      emit_uncaught_checks(
        body, std::next(epilogue), epilogue->location, epilogue->function);
    else if (spec.kind == exception_specificationt::kindt::non_throwing)
      emit_terminate(
        body,
        std::next(epilogue),
        equality2tc(thrown, gen_false_expr()),
        epilogue->location,
        epilogue->function,
        exception_globals::terminate_reason_noexcept);

    body.update();
  }

  goto_programt::targett make_epilogue(goto_programt &body)
  {
    // A function body always terminates with END_FUNCTION as its last
    // instruction, so there is no need to scan for it.
    auto last = std::prev(body.instructions.end());
    assert(last->type == END_FUNCTION);
    auto epilogue = body.insert(last);
    epilogue->make_skip();
    epilogue->location = last->location;
    epilogue->function = last->function;
    return epilogue;
  }

  /// For each region, a dispatch block placed just after its skip-handlers
  /// GOTO (so normal completion bypasses it): branch to the first matching
  /// handler, else propagate to the enclosing region / epilogue.
  void build_dispatch(
    goto_programt &body,
    std::vector<regiont> &regions,
    goto_programt::targett epilogue)
  {
    for (regiont &r : regions)
    {
      r.dispatch = body.insert(std::next(std::next(r.pop)));
      r.dispatch->make_skip();
      r.dispatch->location = r.pop->location;
      r.dispatch->function = r.pop->function;
    }

    for (regiont &r : regions)
    {
      auto pos = std::next(r.dispatch);
      auto add = [&]() {
        auto n = body.insert(pos);
        n->location = r.dispatch->location;
        n->function = r.dispatch->function;
        return n;
      };
      bool catch_all = false;
      for (const handlert &h : r.handlers)
      {
        auto g = add();
        if (h.type == ellipsis_id)
        {
          g->make_goto(h.landing);
          catch_all = true;
          break;
        }
        // A dispatch block is only ever reached with an exception in flight
        // (thrown == true), so the type-match guard alone is sufficient.
        g->make_goto(h.landing, match_guard(h.type));
      }
      if (!catch_all)
        add()->make_goto(target_for(regions, r.parent, epilogue));
    }
  }

  /// Byte offset of the *direct* base subobject of class @p target_tag inside
  /// struct @p st, or nullopt when @p st has no such direct base. Only direct
  /// bases are resolved: a transitive or absent base returns nullopt, so the
  /// caller keeps the plain (unadjusted) cast rather than ever emitting a wrong
  /// offset.
  std::optional<BigInt>
  direct_base_offset(const type2tc &st, const irep_idt &target_tag)
  {
    if (!is_struct_type(st))
      return std::nullopt;
    const struct_type2t &s = to_struct_type(st);
    const std::string want = base_subobject_name(id2string(target_tag));
    for (const irep_idt &m : s.member_names)
      if (m.as_string() == want)
        return member_offset(st, m, &ns);
    return std::nullopt;
  }

  /// The `catch_ptr_type` view of the stored thrown object for a catch of class
  /// @p catch_type. `value` points at the *most-derived* object, so when the
  /// caught type is a base sitting at a non-zero offset inside the dynamic type
  /// (multiple inheritance), the pointer is re-based per the runtime type_id:
  ///   type_id == id(D) ? (T*)((char*)value + off(T in D)) : (T*)value
  /// Only non-zero-offset bases add an arm, so a single-inheritance / exact /
  /// first-base catch keeps exactly the plain `(T*)value` it had.
  expr2tc catch_object_pointer(
    const type2tc &catch_ptr_type,
    const irep_idt &catch_type)
  {
    expr2tc result = typecast2tc(catch_ptr_type, value);

    const irep_idt target_tag = "tag-" + id2string(catch_type);
    const type2tc char_ptr = pointer_type2tc(get_uint8_type());
    for (const auto &[dname, id] : registry.concrete_subtypes(catch_type))
    {
      const symbolt *dsym = ns.lookup(irep_idt("tag-" + id2string(dname)));
      if (!dsym)
        continue;
      std::optional<BigInt> off =
        direct_base_offset(migrate_symbol_type(*dsym), target_tag);
      if (!off || *off == 0)
        continue;
      expr2tc rebased = typecast2tc(
        catch_ptr_type,
        add2tc(
          char_ptr,
          typecast2tc(char_ptr, value),
          constant_int2tc(index_type2(), *off)));
      result = if2tc(
        catch_ptr_type,
        equality2tc(type_id, constant_int2tc(type_id->type, BigInt(id))),
        rebased,
        result);
    }
    return result;
  }

  /// Point every vtable pointer of `obj`, a `catch (T v)` parameter or one of
  /// its base subobjects, at T's own vtables: v is copy-initialised as a T, so
  /// its dynamic type is T, not the thrown class ([except.handle]p15, #8696).
  void reset_vptrs(
    goto_programt &body,
    goto_programt::targett &after,
    const expr2tc &obj,
    const irep_idt &object_tag)
  {
    const type2tc st = ns.follow(obj->type);
    if (!is_struct_type(st))
      return;
    const struct_type2t &s = to_struct_type(st);
    const std::string vptr_suffix = "::@vtable_pointer";
    for (std::size_t i = 0; i < s.members.size(); ++i)
    {
      const std::string name = id2string(s.member_names[i]);
      const expr2tc member = member2tc(s.members[i], obj, s.member_names[i]);
      if (
        name.compare(0, BASE_SUBOBJECT_PREFIX.size(), BASE_SUBOBJECT_PREFIX) ==
        0)
      {
        reset_vptrs(body, after, member, object_tag);
        continue;
      }
      if (
        name.size() <= vptr_suffix.size() ||
        name.compare(
          name.size() - vptr_suffix.size(), vptr_suffix.size(), vptr_suffix) !=
          0)
        continue;
      const std::string vptr_class =
        name.substr(0, name.size() - vptr_suffix.size());
      const symbolt *vtable = ns.lookup(
        irep_idt("virtual_table::" + vptr_class + "@" + id2string(object_tag)));
      if (!vtable)
        continue;
      const expr2tc table = symbol2tc(migrate_symbol_type(*vtable), vtable->id);
      auto assign = body.insert(std::next(after));
      assign->make_assignment();
      assign->code = code_assign2tc(
        member, typecast2tc(s.members[i], address_of2tc(table->type, table)));
      assign->location = after->location;
      assign->function = after->function;
      after = assign;
    }
  }

  /// The value a `catch (T *)` binds: the thrown pointer, converted to `T *`
  /// ([except.handle]p3). A thrown `D *` whose `T` base sits at a non-zero
  /// offset moves to that subobject, and a null pointer stays null (#8695).
  expr2tc
  catch_pointer_value(const type2tc &var_type, const irep_idt &catch_type)
  {
    const type2tc char_ptr = pointer_type2tc(get_uint8_type());
    const expr2tc thrown_ptr =
      dereference2tc(char_ptr, typecast2tc(pointer_type2tc(char_ptr), value));
    expr2tc result = typecast2tc(var_type, thrown_ptr);

    const std::string suffix = "_ptr";
    auto pointee = [&suffix](const irep_idt &name) {
      const std::string s = id2string(name);
      return s.substr(0, s.size() - suffix.size());
    };
    const irep_idt target_tag = "tag-" + pointee(catch_type);
    for (const auto &[dname, id] : registry.concrete_subtypes(catch_type))
    {
      const symbolt *dsym = ns.lookup(irep_idt("tag-" + pointee(dname)));
      if (!dsym)
        continue;
      std::optional<BigInt> off =
        direct_base_offset(migrate_symbol_type(*dsym), target_tag);
      if (!off || *off == 0)
        continue;
      expr2tc rebased = if2tc(
        var_type,
        equality2tc(thrown_ptr, gen_zero(char_ptr)),
        gen_zero(var_type),
        typecast2tc(
          var_type,
          add2tc(char_ptr, thrown_ptr, constant_int2tc(index_type2(), *off))));
      result = if2tc(
        var_type,
        equality2tc(type_id, constant_int2tc(type_id->type, BigInt(id))),
        rebased,
        result);
    }
    return result;
  }

  /// Whether `bind` binds the parameter a handler declares at `decl`: an
  /// assignment, or the `C(&c, &c)` call the frontend emits for a value catch
  /// whose class has a non-trivial copy constructor.
  static bool binds_catch_parameter(
    const goto_programt::instructiont &decl,
    const goto_programt::instructiont &bind)
  {
    if (is_code_assign2t(bind.code))
      return true;
    if (!is_code_function_call2t(bind.code))
      return false;
    const irep_idt &var = to_code_decl2t(decl.code).value;
    const code_function_call2t &call = to_code_function_call2t(bind.code);
    auto names_var = [&var](expr2tc e) {
      while (is_typecast2t(e))
        e = to_typecast2t(e).from;
      return is_address_of2t(e) && is_symbol2t(to_address_of2t(e).ptr_obj) &&
             to_symbol2t(to_address_of2t(e).ptr_obj).thename == var;
    };
    return call.operands.size() >= 2 && names_var(call.operands[0]) &&
           names_var(call.operands[1]);
  }

  /// Whether `it` declares a caught marker or gives one its nondet value.
  static bool is_caught_marker_setup(goto_programt::const_targett it)
  {
    if (it->is_decl())
      return exception_globals::is_caught_marker(
        to_code_decl2t(it->code).value);
    if (!it->is_assign())
      return false;
    const expr2tc &target = to_code_assign2t(it->code).target;
    return is_symbol2t(target) &&
           exception_globals::is_caught_marker(to_symbol2t(target).thename);
  }

  /// The instruction binding the parameter a typed handler declares at
  /// `decl`, past the caught marker convert_cpp_handler declares after it.
  static goto_programt::targett
  binding_of(goto_programt::targett decl, goto_programt::const_targett end)
  {
    auto bind = std::next(decl);
    while (bind != end && is_caught_marker_setup(bind))
      ++bind;
    return bind;
  }

  /// Point the handler's caught marker, which convert_cpp_handler declares
  /// after the parameter's DECL, at the exception object.
  void bind_caught_marker(
    goto_programt &body,
    goto_programt::targett decl,
    const irep_idt &handler_type)
  {
    // mark_decl_as_non_det may have put the parameter's nondet value first.
    if (decl != body.instructions.end() && decl->is_assign())
      ++decl;
    if (
      decl == body.instructions.end() || !decl->is_decl() ||
      !exception_globals::is_caught_marker(to_code_decl2t(decl->code).value))
      return;
    const code_decl2t &d = to_code_decl2t(decl->code);
    const expr2tc marker = symbol2tc(d.type, d.value);
    auto pos = std::next(decl);
    if (
      pos != body.instructions.end() && pos->is_assign() &&
      to_code_assign2t(pos->code).target == marker)
      ++pos;
    auto bind = body.insert(pos);
    bind->make_assignment();
    bind->code = code_assign2tc(marker, typecast2tc(d.type, value));
    bind->location = decl->location;
    bind->function = decl->function;
    caught_markers_[d.value] = {&body, bind, handler_type};
  }

  /// A slot holding objects of a class with a destructor: that destructor's
  /// call on the slot, and the count of handlers active for its object.
  struct destructible_slott
  {
    expr2tc object;
    irep_idt type;
    expr2tc call;
    expr2tc handlers;
  };

  std::vector<destructible_slott> destructible_slots()
  {
    std::vector<destructible_slott> slots;
    for (const exception_slott &slot : storage_)
    {
      code_function_callt dtor;
      if (
        !slot.owned ||
        !get_destructor(ns, migrate_type_back(slot.object->type), dtor))
        continue;
      dtor.arguments().push_back(
        address_of_exprt(migrate_expr_back(slot.object)));
      expr2tc call;
      migrate_expr(dtor, call);

      symbolt sym;
      sym.id = "c:@__ESBMC_exc_handlers$" + std::to_string(slots.size());
      sym.name = sym.id;
      sym.mode = "C";
      sym.set_type(size_type());
      sym.set_value(gen_zero(size_type()));
      sym.lvalue = true;
      sym.static_lifetime = true;
      sym.is_thread_local = true;
      context.move_symbol_to_context(sym);
      handler_counts_.push_back(symbol2tc(size_type2(), sym.id));
      slots.push_back({slot.object, slot.type, call, handler_counts_.back()});
    }
    return slots;
  }

  /// Destroy each exception object when the last handler active for it exits
  /// other than by propagating it ([except.throw]/4). Each landing counts its
  /// handler in, each exit through a caught marker's DEAD counts it out. A
  /// `throw;` (DEAD tagged #rethrow) or a callee's exception (#exception_exit)
  /// propagates the object exactly when it is the one in flight.
  void destroy_caught_objects(goto_functionst &goto_functions)
  {
    // An exception_ptr can keep the object past its handler; leave it alive.
    if (
      caught_markers_.empty() || program_calls(
                                   goto_functions,
                                   "c:@F@__ESBMC_current_exception_raw",
                                   &entry_reachable_))
      return;
    const std::vector<destructible_slott> slots = destructible_slots();
    if (slots.empty())
      return;

    for (const auto &[name, marker] : caught_markers_)
      for (const destructible_slott &slot : slots)
        if (catches_slot(marker.type, slot))
        {
          const expr2tc m = to_code_assign2t(marker.bind->code).target;
          const expr2tc one = constant_int2tc(slot.handlers->type, BigInt(1));
          auto at = std::next(marker.bind);
          guarded(
            *marker.body,
            at,
            notequal2tc(m, address_in(m, slot)),
            code_assign2tc(
              slot.handlers, add2tc(slot.handlers->type, slot.handlers, one)));
        }

    for (auto &fn : goto_functions.function_map)
    {
      goto_programt &body = fn.second.body;
      const std::size_t size = body.instructions.size();
      for (auto it = body.instructions.begin(); it != body.instructions.end();
           ++it)
        if (it->type == DEAD)
          destroy_at_exit(body, it, slots);
      if (body.instructions.size() != size)
        body.update();
    }
  }

  bool catches_slot(const irep_idt &handler, const destructible_slott &slot)
  {
    return handler == ellipsis_id || registry.is_subtype(slot.type, handler);
  }

  static expr2tc address_in(const expr2tc &marker, const destructible_slott &s)
  {
    return typecast2tc(marker->type, address_of2tc(s.object->type, s.object));
  }

  /// Insert `IF skip GOTO after; code; after: SKIP` before `at`.
  static void guarded(
    goto_programt &body,
    goto_programt::targett at,
    const expr2tc &skip,
    const expr2tc &code)
  {
    auto after = body.insert(at);
    auto ins = body.insert(after);
    auto test = body.insert(ins);
    for (auto t : {test, ins, after})
    {
      t->location = at->location;
      t->function = at->function;
    }
    test->make_goto(after, skip);
    test->location.property("skipped");
    if (is_code_function_call2t(code))
      ins->make_function_call(code);
    else
      ins->make_assignment();
    ins->code = code;
    after->make_skip();
  }

  void destroy_at_exit(
    goto_programt &body,
    goto_programt::targett dead,
    const std::vector<destructible_slott> &slots)
  {
    auto marker = caught_markers_.find(to_code_dead2t(dead->code).value);
    if (marker == caught_markers_.end())
      return;
    const expr2tc m = to_code_assign2t(marker->second.bind->code).target;
    const bool propagating = dead->location.get_bool("#rethrow") ||
                             dead->location.get_bool("#exception_exit");
    const expr2tc kept = propagating
                           ? equality2tc(typecast2tc(m->type, value), m)
                           : gen_false_expr();
    for (const destructible_slott &slot : slots)
    {
      if (!catches_slot(marker->second.type, slot))
        continue;
      const expr2tc other = notequal2tc(m, address_in(m, slot));
      const expr2tc one = constant_int2tc(slot.handlers->type, BigInt(1));
      guarded(
        body,
        dead,
        other,
        code_assign2tc(
          slot.handlers, sub2tc(slot.handlers->type, slot.handlers, one)));
      guarded(
        body,
        dead,
        or2tc(
          or2tc(
            other, notequal2tc(slot.handlers, gen_zero(slot.handlers->type))),
          kept),
        slot.call);
    }
  }

  /// Insert `__ESBMC_exc_thrown = false` before a handler and rewrite its
  /// `var = NONDET` binding to read the thrown object via __ESBMC_exc_value:
  ///   catch (T &v): v is a T* — bind the address      v = (T*)value
  ///   catch (T  v): v is a T  — copy (slice) the object v = *(T*)value
  /// (pointer catches `catch (T*)` are filtered out earlier, so a pointer-typed
  /// bound variable is always a reference catch.)
  goto_programt::targett make_landing(goto_programt &body, const handlert &h)
  {
    auto landing = body.insert(h.target);
    landing->make_assignment();
    landing->code = code_assign2tc(thrown, gen_false_expr());
    landing->location = h.target->location;
    landing->function = h.target->function;

    // The handler body begins after the catch marker, plus the parameter
    // binding for a typed catch. The decrement of the uncaught count goes
    // there, so it happens once the exception has entered its handler
    // ([except.uncaught]) and after the catch-parameter is bound (§5.5). Anchor
    // the handler prologue (uncaught decrement, handled-stack push) so it
    // precedes the handler body. A typed catch reassigns this to its binding
    // instruction below; a catch-all has no binding, and its `h.target` is the
    // body's first instruction, so anchoring on `landing` keeps the push ahead
    // of a bare `throw;` (otherwise it landed after the rethrow, leaving the
    // handled stack empty so the re-raise found no exception -- #6297).
    auto before_body = landing;
    const auto end = body.instructions.end();
    bind_caught_marker(
      body, h.type == ellipsis_id ? h.target : std::next(h.target), h.type);
    auto bind = h.type == ellipsis_id ? end : binding_of(h.target, end);
    if (bind != end && is_code_function_call2t(bind->code))
    {
      // catch (C c) with a non-trivial copy constructor: the frontend emits
      // C(&c, &c), whose source stands for the exception object. The handler
      // is not active until c is built, so an exception from the copy calls
      // std::terminate ([except.handle]/15, [except.terminate]/1), as one
      // escaping a destructor during unwinding does.
      bind->location = h.target->location;
      bind->location.set("#during_unwind", true);
      bind->location.set(
        "#terminate_comment",
        "exception escaped the copy of a catch parameter");
      code_function_call2t &call = to_code_function_call2t(bind->code);
      const type2tc &var_type = to_code_decl2t(h.target->code).type;
      call.operands[1] = typecast2tc(
        call.operands[1]->type,
        catch_object_pointer(pointer_type2tc(var_type), h.type));
      before_body = bind;
    }
    else if (bind != end)
    {
      const expr2tc &var = to_code_assign2t(bind->code).target;
      // A reference catch `catch (T &)` binds the address: var (a T*) = value.
      // A value catch `catch (T)` and a pointer catch `catch (T*)` both copy
      // the stored object/pointer out: var = *(decltype(var)*)value. The two
      // pointer-typed forms are told apart by the catch type's `_ptr` suffix.
      bool ref_catch = is_pointer_type(var->type) && !is_pointer_catch(h.type);
      // View the stored object as the caught class, re-basing to the correct
      // base subobject when the catch is by a non-zero-offset base of a
      // multiple-inheritance dynamic type (else a plain cast).
      type2tc catch_ptr_type =
        ref_catch ? var->type : pointer_type2tc(var->type);
      expr2tc obj_ptr = catch_object_pointer(catch_ptr_type, h.type);
      expr2tc src = ref_catch ? obj_ptr : dereference2tc(var->type, obj_ptr);
      if (is_pointer_catch(h.type) && is_pointer_type(var->type))
        src = catch_pointer_value(var->type, h.type);
      bind->code = code_assign2tc(var, src);
      before_body = bind;
      // `var` referred into the code just replaced; read the target back.
      if (!ref_catch && !is_pointer_catch(h.type))
        reset_vptrs(
          body,
          before_body,
          to_code_assign2t(bind->code).target,
          "tag-" + id2string(h.type));
    }

    auto insert_after = before_body;
    if (track_uncaught_)
    {
      auto dec = body.insert(std::next(insert_after));
      dec->make_assignment();
      dec->code = adjust_uncaught(-1);
      dec->location = h.target->location;
      dec->function = h.target->function;
      insert_after = dec;
    }

    expr2tc push = make_c_helper_call(exception_globals::push_handled_id);
    if (!is_nil_expr(push))
    {
      auto p = body.insert(std::next(insert_after));
      p->make_function_call(push);
      p->location = h.target->location;
      p->function = h.target->function;
    }
    return landing;
  }

  void
  build_handled_stack(goto_programt &body, const std::vector<regiont> &regions)
  {
    expr2tc pop = make_c_helper_call(exception_globals::pop_handled_id);
    if (is_nil_expr(pop))
      return;

    for (const regiont &r : regions)
    {
      auto p = body.insert(r.after_try);
      p->make_function_call(pop);
      p->location = r.after_try->location;
      p->function = r.after_try->function;
      // A handler leaves by jumping to after_try; the try's own exit, the
      // GOTO after its CATCH-pop, must not pop.
      for (auto it = std::next(r.pop, 2); it != p; ++it)
        for (auto &target : it->targets)
          if (target == r.after_try)
            target = p;
    }
  }

  /// `typeid in { id(T) : T <: catch_type }`.
  expr2tc match_guard(const irep_idt &catch_type)
  {
    expr2tc disj;
    for (unsigned id : registry.concrete_subtype_ids(catch_type))
    {
      expr2tc eq =
        equality2tc(type_id, constant_int2tc(type_id->type, BigInt(id)));
      disj = is_nil_expr(disj) ? eq : or2tc(disj, eq);
    }
    return is_nil_expr(disj) ? gen_false_expr() : disj;
  }

  /// `__ESBMC_exc_typeid ∈ { id(T) : T <: some allowed type }` — the in-flight
  /// exception is permitted by a dynamic exception specification. Nil when the
  /// specification allows nothing (a no-throw spec), so callers fall back to
  /// the plain `!thrown` boundary check.
  expr2tc spec_guard(const std::vector<irep_idt> &spec_types)
  {
    expr2tc disj;
    for (const irep_idt &t : spec_types)
      for (unsigned id : registry.concrete_subtype_ids(t))
      {
        expr2tc eq =
          equality2tc(type_id, constant_int2tc(type_id->type, BigInt(id)));
        disj = is_nil_expr(disj) ? eq : or2tc(disj, eq);
      }
    return disj;
  }

  /// A call to the std::unexpected dispatcher (__ESBMC_run_unexpected), which
  /// invokes the handler installed via std::set_unexpected or, when none is
  /// installed, the default handler (which calls std::terminate). Nil when the
  /// exception OM is not linked, in which case the caller falls back to an
  /// immediate specification-violation.
  expr2tc make_unexpected_call()
  {
    const symbolt *h = ns.lookup("c:@F@__ESBMC_run_unexpected");
    if (!h)
      return expr2tc();
    code_function_callt fc;
    fc.function() = symbol_exprt(h->id, h->get_type());
    expr2tc call;
    migrate_expr(fc, call);
    return call;
  }

  /// A call to the std::terminate() operational model, or nil when it is not
  /// linked into the program. The OM loads current_terminate_handler (honouring
  /// std::set_terminate), calls it, and asserts on return/throw; its default
  /// handler asserts "terminate called after throwing an exception". The OM is
  /// only present when the program references the exception library — which it
  /// must to install a custom handler — so its absence means the default
  /// (assert) behaviour, which emit_terminate falls back to.
  /// Emit a lowering-synthesized terminate point just before @p before. These
  /// (noexcept/throw-spec violation, uncaught exception at the program entry,
  /// bare throw with no active exception) are verification errors in ESBMC's
  /// model, so they are asserted directly — NOT routed through the OM
  /// std::terminate() — and reported as FAILED. Routing through the OM would
  /// let a custom std::set_terminate handler that ends the path (e.g. abort(),
  /// modeled as assume(0)) silently swallow the violation, a false negative. A
  /// user-written std::terminate() call is an ordinary function call into the
  /// OM and is unaffected. @p skip_cond is the condition under which execution
  /// continues past the point without terminating (nil = always terminate); the
  /// assertion is assert(skip_cond), or assert(false) when skip_cond is nil. @p
  /// reason selects the diagnostic comment, unless @p comment_override is
  /// non-empty, in which case it is used verbatim (used by the typed
  /// uncaught-exception partition to name the escaping type). Returns the
  /// inserted instruction so callers can target it with a goto.
  goto_programt::targett emit_terminate(
    goto_programt &body,
    goto_programt::targett before,
    const expr2tc &skip_cond,
    const locationt &loc,
    const irep_idt &fn,
    exception_globals::terminate_reasont reason,
    const std::string &comment_override = {})
  {
    auto setmeta = [&](goto_programt::targett n) {
      n->location = loc;
      n->function = fn;
    };

    // A lowering-synthesized terminate point (a noexcept/throw-spec violation
    // or an uncaught exception at the program entry) is a verification error in
    // ESBMC's model regardless of any installed std::set_terminate handler
    // ([except.terminate]: reaching std::terminate is abnormal termination, and
    // a handler that returns is itself undefined). Assert the violation
    // directly so it is reported as FAILED — routing it through the OM
    // std::terminate() would let a custom handler that ends the path (e.g.
    // abort(), modeled as assume(0)) silently swallow the violation, a false
    // negative. A *user* `std::terminate()` call is an ordinary function call
    // into the OM and is unaffected by this path; only the
    // dynamic-spec/noexcept/uncaught checks synthesized here use
    // emit_terminate.
    auto first = body.insert(before);
    first->make_assertion(
      is_nil_expr(skip_cond) ? gen_false_expr() : skip_cond);
    setmeta(first);
    first->location.property("exception");
    if (!comment_override.empty())
    {
      first->location.comment(comment_override);
      return first;
    }
    switch (reason)
    {
    case exception_globals::terminate_reason_uncaught:
      first->location.comment("uncaught exception");
      break;
    case exception_globals::terminate_reason_noexcept:
      first->location.comment("noexcept specification violated");
      break;
    case exception_globals::terminate_reason_exception_spec:
      first->location.comment("exception specification violated");
      break;
    case exception_globals::terminate_reason_no_active:
      first->location.comment("throw with no active exception");
      break;
    case exception_globals::terminate_reason_unwinding:
      first->location.comment(
        "exception escaped a destructor during stack unwinding");
      break;
    default:
      first->location.comment("terminate called after throwing an exception");
      break;
    }
    return first;
  }

  /// Whether an escaping exception of type @p name is a property. One that is
  /// not still ends the run, so nothing after its raise is reached.
  bool reports_escape(const irep_idt &name) const
  {
    return !unreported.count(name) && checks_exception(registry, name, checked);
  }

  /// The uncaught-exception check at a program-entry epilogue, partitioned by
  /// the escaping exception's dynamic type. Each throwable type T gets its own
  /// property `assert(!(thrown && typeid == id(T)))` with a comment naming T,
  /// so a distinct verdict ("uncaught exception: IndexError") surfaces per
  /// family. A final residual property covers any in-flight typeid outside that
  /// set, keeping the partition complete: the conjunction of all
  /// skip-conditions is exactly `thrown == false`, identical to the single
  /// generic assert it replaces. The properties are inserted before @p before
  /// in program order; returns the head (first property), so a caller can
  /// target it with a goto.
  goto_programt::targett emit_uncaught_checks(
    goto_programt &body,
    goto_programt::targett before,
    const locationt &loc,
    const irep_idt &fn)
  {
    auto typeid_eq = [&](const irep_idt &name) {
      return equality2tc(
        type_id, constant_int2tc(type_id->type, BigInt(registry.id_of(name))));
    };

    // Residual guard: typeid matches one of the known throwable types. A state
    // with no known type in flight fails only the residual "uncaught
    // exception".
    expr2tc known_disj;
    goto_programt::targett head = before;
    bool have_head = false;
    auto emit =
      [&](const expr2tc &escapes, const locationt &at, const irep_idt &name) {
        auto t = emit_terminate(
          body,
          before,
          not2tc(escapes),
          at,
          fn,
          exception_globals::terminate_reason_uncaught,
          "uncaught exception: " + name.as_string());
        if (!have_head)
        {
          head = t;
          have_head = true;
        }
      };

    for (const irep_idt &name : thrown_dynamic_types_)
    {
      // #10257: also kept out of known_disj, so a missed caller fails.
      if (reports_escape(name) && !reachable_thrown_types_.count(name))
        continue;
      expr2tc eq = typeid_eq(name);
      known_disj = is_nil_expr(known_disj) ? eq : or2tc(known_disj, eq);
      if (!reports_escape(name))
        continue;
      const expr2tc t_escapes = and2tc(thrown, eq);
      const std::vector<throw_sitet> &sites = throw_sites(name);

      // With at most one site there is one statement to name, so no split is
      // needed, and the check must not depend on the site id: a C/C++ rethrow
      // through the handled-exception helper restores typeid and value but
      // leaves the site id of whatever was raised last.
      if (sites.size() <= 1)
      {
        emit(t_escapes, sites.empty() ? loc : sites.front().loc, name);
        continue;
      }

      // Several sites: one property per raise, each at its own statement
      // (issue #7769), then a residual for a site id matching none of them --
      // an unattributable raise or a stale id left by a rethrow. The site
      // conditions are exhaustive by construction, so the conjunction of these
      // skip conditions is exactly !(thrown && typeid == id(T)), the single
      // check they replace.
      expr2tc site_disj;
      for (const throw_sitet &st : sites)
      {
        expr2tc at_site =
          equality2tc(site, constant_int2tc(site->type, BigInt(st.id)));
        site_disj =
          is_nil_expr(site_disj) ? at_site : or2tc(site_disj, at_site);
        emit(and2tc(t_escapes, at_site), st.loc, name);
      }
      emit(and2tc(t_escapes, not2tc(site_disj)), loc, name);
    }

    // Residual: assert(thrown == false || typeid ∈ known). With no known types
    // this degrades to the original assert(thrown == false).
    expr2tc not_thrown = equality2tc(thrown, gen_false_expr());
    auto residual = emit_terminate(
      body,
      before,
      is_nil_expr(known_disj) ? not_thrown : or2tc(not_thrown, known_disj),
      loc,
      fn,
      exception_globals::terminate_reason_uncaught);
    return have_head ? head : residual;
  }

  /// Enforce a dynamic exception specification throw(allowed...) (including the
  /// empty throw()) at the epilogue. When an exception the spec does not permit
  /// is propagating out, run the std::unexpected handler and re-check: a
  /// handler that rethrows a permitted type lets it propagate; anything else
  /// (handler returns, rethrows a disallowed type, or no handler installed) is
  /// a violation. Mirrors the imperative goto_symext path: one handler call, no
  /// std::bad_exception substitution.
  void build_dynamic_spec_check(
    goto_programt &body,
    goto_programt::targett epilogue,
    const std::vector<irep_idt> &allowed,
    bool is_entry)
  {
    const locationt loc = epilogue->location;
    const irep_idt fn = epilogue->function;
    auto last = std::next(epilogue); // END_FUNCTION

    auto ins = [&](goto_programt::targett pos) {
      auto n = body.insert(pos);
      n->location = loc;
      n->function = fn;
      return n;
    };
    auto not_thrown = [&]() { return equality2tc(thrown, gen_false_expr()); };
    // spec_guard returns nil for the empty spec throw() (nothing permitted).
    auto permitted = [&]() {
      expr2tc g = spec_guard(allowed);
      return is_nil_expr(g) ? gen_false_expr() : g;
    };

    // Where a permitted (or absent) exception continues. For an entry function
    // any escape is uncaught, so route there to an uncaught assertion instead
    // of returning it to a (non-existent) caller.
    goto_programt::targett ret = last;
    if (is_entry)
      ret = emit_uncaught_checks(body, last, loc, fn);

    // The violation point: always terminate (reached only on a genuine
    // disallowed escape, including the handler returning without throwing).
    auto fail = emit_terminate(
      body,
      ret,
      expr2tc(),
      loc,
      fn,
      exception_globals::terminate_reason_exception_spec);

    // No exception in flight -> done.
    ins(fail)->make_goto(ret, not_thrown());
    // Permitted by the specification -> let it propagate.
    ins(fail)->make_goto(ret, permitted());

    // Disallowed: run the unexpected handler (if any) and re-check.
    expr2tc call = make_unexpected_call();
    if (!is_nil_expr(call))
    {
      // Clear `thrown` so the handler runs with no exception in flight; keep
      // typeid/value naming the original exception.
      auto clear = ins(fail);
      clear->make_assignment();
      clear->code = code_assign2tc(thrown, gen_false_expr());

      // Make the original exception the "currently handled" one for the
      // duration of the handler, so a bare `throw;` in it re-raises the
      // original
      // ([except.throw]/8, [except.unexpected]) via __ESBMC_rethrow_current
      // rather than terminating on an empty handled stack.
      expr2tc push = make_c_helper_call(exception_globals::push_handled_id);
      if (!is_nil_expr(push))
        ins(fail)->make_function_call(push);

      ins(fail)->make_function_call(call);

      // Balance the handled stack. A throw out of the handler leaves `thrown`
      // set, so pop preserves the newly in-flight exception; a normal return
      // leaves it clear and we fall to the violation assert below regardless.
      expr2tc pop = make_c_helper_call(exception_globals::pop_handled_id);
      if (!is_nil_expr(pop))
        ins(fail)->make_function_call(pop);

      // Handler returned without throwing -> the specification is violated.
      ins(fail)->make_goto(fail, not_thrown());

      // Past the guard above the handler must have thrown, so wire_throw has
      // already counted its throw as a fresh uncaught exception. That throw
      // *replaces* the original in-flight exception ([except.unexpected]), so
      // drop the original's contribution to the per-thread uncaught count —
      // exactly one exception is uncaught after the replacement, not two.
      if (track_uncaught_)
      {
        auto a_cnt = ins(fail);
        a_cnt->make_assignment();
        a_cnt->code = adjust_uncaught(-1);
      }

      // Handler threw a permitted type -> let it propagate.
      ins(fail)->make_goto(ret, permitted());

      // Handler threw a disallowed type: substitute std::bad_exception
      // ([except.unexpected]/2). The substitute propagates when the spec lists
      // bad_exception, and otherwise stays disallowed and falls through to the
      // terminate assert — which reports the violation directly (FAILED)
      // instead of routing through std::terminate(), whose custom handler could
      // end the path and swallow it.
      expr2tc bad_exc_obj = build_bad_exception_object();
      if (!is_nil_expr(bad_exc_obj))
      {
        const unsigned bad_id = registry.id_of(bad_exception_name_);
        auto a_tid = ins(fail);
        a_tid->make_assignment();
        a_tid->code = code_assign2tc(
          type_id, constant_int2tc(type_id->type, BigInt(bad_id)));

        auto a_val = ins(fail);
        a_val->make_assignment();
        a_val->code = code_assign2tc(
          value,
          typecast2tc(
            value->type, address_of2tc(bad_exc_obj->type, bad_exc_obj)));

        ins(fail)->make_goto(ret, permitted());
      }
    }
    // Fall through to fail.
  }

  /// A fresh static std::bad_exception object for the [except.unexpected]/2
  /// substitution, or nil when the <exception> model's bad_exception is not in
  /// the symbol table. As with build_bad_cast_throw the object's state is
  /// irrelevant — only its type identity (recorded in bad_exception_name_ for
  /// the caller's typeid) and address matter. Built at most once and reused.
  expr2tc build_bad_exception_object()
  {
    if (!is_nil_expr(bad_exception_obj_))
      return bad_exception_obj_;

    const symbolt *sym = ns.lookup("tag-std::bad_exception");
    if (!sym)
      sym = ns.lookup("tag-class std::bad_exception");
    if (!sym)
      return expr2tc();

    bad_exception_name_ =
      irep_idt(id2string(sym->id).substr(4)); // strip "tag-"
    bad_exception_obj_ =
      make_exception_storage(migrate_symbol_type(*sym), bad_exception_name_);
    return bad_exception_obj_;
  }

  expr2tc bad_exception_obj_;
  irep_idt bad_exception_name_;

  /// Replace a throw with: arm the globals (or, for a rethrow, just re-raise
  /// the in-flight one) and branch to the enclosing dispatch / epilogue.
  void wire_throw(
    goto_programt &body,
    goto_programt::targett thr,
    goto_programt::targett dest)
  {
    const code_cpp_throw2t throw_ref = to_code_cpp_throw2t(thr->code); // copy
    const locationt loc = resolved_raise_location(thr);
    const irep_idt fn = thr->function;

    auto pos = std::next(thr);
    auto add = [&]() {
      auto n = body.insert(pos);
      n->location = loc;
      n->function = fn;
      return n;
    };

    // A bare `throw;` re-raises the exception currently being handled. When the
    // handled-stack OM is linked (C/C++), the helper re-raises from that stack
    // and calls std::terminate if none is being handled ([except.throw]/9).
    if (is_nil_expr(throw_ref.operand))
    {
      expr2tc call = make_c_helper_call(exception_globals::rethrow_current_id);
      if (!is_nil_expr(call))
      {
        thr->make_function_call(call);
        add()->make_goto(dest);
        return;
      }
      // Fallback without the handled-stack OM (e.g. Python): re-raise inline
      // from the globals — typeid/value still hold the active exception
      // (clear-on-catch reset only `thrown`); with none in flight, terminate.
      thr->make_skip();
      auto reraise = add();
      reraise->make_assignment();
      reraise->code = code_assign2tc(thrown, gen_true_expr());
      if (track_uncaught_)
      {
        auto a_cnt = add();
        a_cnt->make_assignment();
        a_cnt->code = adjust_uncaught(+1);
      }
      add()->make_goto(dest);
      expr2tc has_exc =
        notequal2tc(type_id, constant_int2tc(type_id->type, BigInt(0)));
      emit_terminate(
        body,
        reraise,
        has_exc,
        loc,
        fn,
        exception_globals::terminate_reason_no_active);
      return;
    }

    thr->make_assignment();
    thr->code = code_assign2tc(thrown, gen_true_expr());

    // A real throw arms the globals from the thrown object.
    {
      const unsigned tid = registry.id_of(throw_ref.exception_list.front());
      auto a_tid = add();
      a_tid->make_assignment();
      a_tid->code =
        code_assign2tc(type_id, constant_int2tc(type_id->type, BigInt(tid)));

      // Which statement raised, for the uncaught-exception property to name
      // (issue #7769). Written at every real throw, the unattributable ones
      // included: a stale id left over from a caught exception would otherwise
      // attribute this raise to the wrong statement.
      auto a_site = add();
      a_site->make_assignment();
      a_site->code = code_assign2tc(
        site, constant_int2tc(site->type, BigInt(resolved_site_id(thr))));

      // Copy the thrown object into a stable static slot, then point the global
      // at the copy — the operand is a temporary whose frame may be gone by the
      // time a handler (possibly in a caller) reads it.
      expr2tc storage = make_exception_storage(
        throw_ref.operand->type,
        throw_ref.exception_list.front(),
        thr->location.get_bool("#owns_operand"));
      auto a_copy = add();
      a_copy->make_assignment();
      a_copy->code = code_assign2tc(storage, throw_ref.operand);

      auto a_val = add();
      a_val->make_assignment();
      expr2tc addr = address_of2tc(storage->type, storage);
      a_val->code = code_assign2tc(value, typecast2tc(value->type, addr));
    }

    // The new exception is now uncaught until it reaches its handler.
    if (track_uncaught_)
    {
      auto a_cnt = add();
      a_cnt->make_assignment();
      a_cnt->code = adjust_uncaught(+1);
    }

    add()->make_goto(dest);
  }

  /// After a call that may throw, branch to the enclosing dispatch / epilogue
  /// if the callee left an exception in flight, first destroying the caller's
  /// automatic objects goto_convertt::record_exception_unwind attached to the
  /// call. `thrown` is cleared while they run, so their destructors are not
  /// cut short by their own propagation guards or noexcept checks.
  void wire_call(
    goto_programt &body,
    goto_programt::targett call,
    goto_programt::targett dest)
  {
    const auto after = std::next(call);
    // A destructor run by a throw's unwinding that lets an exception escape
    // calls std::terminate ([except.terminate]p1.4).
    if (call->location.get_bool("#during_unwind"))
    {
      const std::string comment =
        id2string(call->location.get("#terminate_comment"));
      call->location.remove("#during_unwind");
      call->location.remove("#terminate_comment");
      emit_terminate(
        body,
        after,
        not2tc(thrown),
        call->location,
        call->function,
        exception_globals::terminate_reason_unwinding,
        comment);
      return;
    }
    const irept unwind = call->location.find("#exception_unwind");
    call->location.remove("#exception_unwind");
    auto add = [&]() {
      auto t = body.insert(after);
      t->location = call->location;
      t->function = call->function;
      return t;
    };

    if (unwind.get_sub().empty())
    {
      auto g = add();
      g->make_goto(dest, thrown);
      g->location.property("skipped");
      return;
    }

    auto skip = add();
    skip->make_goto(after, not2tc(thrown));
    skip->location.property("skipped");
    auto clear = add();
    clear->make_assignment();
    clear->code = code_assign2tc(thrown, gen_false_expr());
    // A destructor run here may throw and catch internally, which overwrites
    // the in-flight exception's state.
    std::vector<std::pair<expr2tc, expr2tc>> saved;
    for (const expr2tc &global : {type_id, value, site})
    {
      const expr2tc local = unwind_save_slot(call->function, global->type);
      auto decl = add();
      decl->make_decl();
      decl->code = code_decl2tc(local->type, to_symbol2t(local).thename);
      auto save = add();
      save->make_assignment();
      save->code = code_assign2tc(local, global);
      saved.emplace_back(global, local);
    }
    for (const irept &entry : unwind.get_sub())
    {
      expr2tc code;
      migrate_expr(static_cast<const exprt &>(entry), code);
      auto t = add();
      if (is_code_dead2t(code))
      {
        t->make_dead();
        t->location.set("#exception_exit", true);
      }
      else
        t->make_function_call(code);
      t->code = code;
    }
    for (const auto &[global, local] : saved)
    {
      auto restore = add();
      restore->make_assignment();
      restore->code = code_assign2tc(global, local);
    }
    auto set = add();
    set->make_assignment();
    set->code = code_assign2tc(thrown, gen_true_expr());
    add()->make_goto(dest);
  }

  expr2tc unwind_save_slot(const irep_idt &function, const type2tc &type)
  {
    const std::string id = id2string(function) + "::$tmp::__ESBMC_exc_saved$" +
                           std::to_string(unwind_save_counter++);
    symbolt sym;
    sym.id = id;
    sym.name = id;
    sym.mode = "C";
    sym.set_type(migrate_type_back(type));
    sym.lvalue = true;
    context.move_symbol_to_context(sym);
    return symbol2tc(type, irep_idt(id));
  }
};
} // namespace

bool checks_exception(
  const exception_typeidt &types,
  const irep_idt &type,
  const std::vector<irep_idt> &checked)
{
  return checked.empty() ||
         std::any_of(checked.begin(), checked.end(), [&](const irep_idt &c) {
           return types.is_subtype(type, c);
         });
}

namespace
{
// An operational model raises a Python exception it cannot throw as an assert
// whose comment reads "<Type>: <message>", e.g. "KeyError: key not found".
// When no checked type covers <Type>, assume the condition instead, so the
// path ends there unreported, as an unchecked raise does. No assert precedes
// the assume, so it is a plain one, which the forward condition sees. A Python
// assert, whose message may look the same, raises AssertionError instead.
void assume_unchecked_model_exceptions(
  goto_functionst &goto_functions,
  const namespacet &ns,
  const std::vector<irep_idt> &checked)
{
  const exception_typeidt types(ns);
  for (auto &[id, fn] : goto_functions.function_map)
    for (goto_programt::instructiont &i : fn.body.instructions)
    {
      const std::string &comment = i.location.comment().as_string();
      const std::size_t colon = comment.find(':');
      if (
        !i.is_assert() || colon == std::string::npos ||
        i.location.get_bool("ends_path"))
        continue;
      const irep_idt type = comment.substr(0, colon);
      if (
        types.is_subtype(type, "BaseException") &&
        !checks_exception(types, type, checked))
        i.make_assumption(expr2tc(i.guard));
    }
}
} // namespace

void remove_exceptions(
  goto_functionst &goto_functions,
  contextt &context,
  const namespacet &ns,
  const std::set<irep_idt> &unreported,
  const std::vector<irep_idt> &checked)
{
  // A program with no throw/catch needs no exception machinery. Skip entirely
  // so the pass is a true no-op for exception-free programs — otherwise it
  // would add the exception-state globals to __ESBMC_main, perturbing analyses
  // that inspect program state on programs that have nothing to do with
  // exceptions (e.g. termination's recurrent-set search, function-contract
  // frames).
  if (!checked.empty())
    assume_unchecked_model_exceptions(goto_functions, ns, checked);
  if (!exception_loweringt::program_uses_exceptions(goto_functions))
    return;
  create_exception_state_symbols(context);
  exception_loweringt(context, ns, unreported, checked).run(goto_functions);
}

std::vector<irep_idt> python_checked_exceptions(const optionst &options)
{
  std::vector<irep_idt> checked;
  std::istringstream listed(options.get_option("python-check-exceptions"));
  for (std::string name; std::getline(listed, name, ',');)
    checked.emplace_back(name);
  return checked;
}

std::set<irep_idt>
entry_reachable_functions(const goto_functionst &gf, const contextt &context)
{
  return exception_loweringt::reachable_functions(gf, context);
}
