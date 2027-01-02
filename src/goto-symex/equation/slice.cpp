#include <goto-symex/equation/slice.h>

#include <util/base/prefix.h>
static bool no_slice(const symbol2t &sym)
{
  return config.no_slice_names.contains(sym.thename.as_string()) ||
         config.no_slice_ids.contains(sym.get_symbol_name());
}

/// Whether converting @p e may read an object's address, which makes the solver
/// assert the memory layout (smt_solver_baset::lay_out_objects).
static bool reads_address(const expr2tc &e)
{
  if (is_typecast2t(e))
  {
    const expr2tc &from = to_typecast2t(e).from;
    return is_pointer_type(e->type) != is_pointer_type(from->type) &&
           !is_bool_type(e->type) &&
           !(is_constant_int2t(from) && to_constant_int2t(from).value == 0);
  }
  if (is_member2t(e))
  {
    const type2tc &source = to_member2t(e).source_value->type;
    return is_union_type(source) && holds_pointer(source);
  }
  if (!is_bitcast2t(e) && !is_byte_extract2t(e) && !is_byte_update2t(e))
    return false;
  bool found = holds_pointer(e->type);
  e->foreach_operand([&found](const expr2tc &op) {
    found = found || (!is_nil_expr(op) && holds_pointer(op->type));
  });
  return found;
}

/// Whether a step of @p eq makes a pointer from an integer or from bytes.
template <class Steps>
static bool makes_pointer(const Steps &eq)
{
  std::unordered_set<const expr2t *> seen;
  std::vector<expr2tc> worklist;
  for (const auto &step : eq)
  {
    if (!step.ignore)
      worklist.push_back(step.cond);
    while (!worklist.empty())
    {
      const expr2tc cur = std::move(worklist.back());
      worklist.pop_back();
      if (is_nil_expr(cur) || !seen.insert(cur.get()).second)
        continue;
      if (reads_address(cur) && holds_pointer(cur->type))
        return true;
      cur->foreach_operand(
        [&worklist](const expr2tc &op) { worklist.push_back(op); });
    }
  }
  return false;
}

void symex_slicet::collect_dependencies(const expr2tc &expr)
{
  // Explicit worklist (not recursion): guard and-chains are left-leaning and
  // can be thousands deep, which would overflow the stack on a recursive walk.
  //
  // Two-color DFS memo: a node is WHITE (unseen), GREY (on the worklist this
  // call, children in flight) or BLACK (in #collected_cache — fully drained,
  // so every symbol in its subtree is already in #depends). Collection is
  // purely monotone (depends.insert only), so the memo is unconditionally
  // sound: skipping a BLACK node is a no-op. A node is promoted to BLACK only
  // in post-order, after its subtree is drained — this prevents the pre-order
  // partial-subtree bug where a node is marked done before its children are.
  // The shared guard and-chain prefix is therefore walked once overall (the
  // per-step re-walk goes from Θ(N²) to O(N)). An explicit worklist (not
  // recursion) keeps a thousands-deep left-leaning chain off the call stack.
  struct FrameT
  {
    expr2tc expr;
    bool children_done; // true on the second (post-order) visit
  };

  std::unordered_set<const expr2t *> grey_set; // GREY: in-flight this call
  std::vector<FrameT> worklist{FrameT{expr, false}};
  while (!worklist.empty())
  {
    FrameT frame = std::move(worklist.back());
    worklist.pop_back();
    const expr2tc &cur = frame.expr;
    if (is_nil_expr(cur))
      continue;

    if (frame.children_done)
    {
      // Post-order: children are done. Insert symbol, then promote to BLACK.
      if (is_symbol2t(cur))
        depends.insert(to_symbol2t(cur).get_symbol_name());
      grey_set.erase(cur.get());
      collected_cache.insert(cur.get());
      continue;
    }

    // Pre-order: first visit.
    if (collected_cache.contains(cur.get())) // BLACK: subtree already collected
      continue;
    if (!grey_set.insert(cur.get()).second) // GREY: already queued this call
      continue;

    address_read = address_read || reads_address(cur);

    // Push post-order sentinel BEFORE children so it fires after all children.
    worklist.push_back(FrameT{cur, true});
    cur->foreach_operand([&worklist](const expr2tc &e) {
      if (!is_nil_expr(e))
        worklist.push_back(FrameT{e, false});
    });
    // A variable-length array's size is read through the type of every
    // expression that indexes it, so its definition is a dependency too.
    for (type2tc t = cur->type; !is_nil_type(t);)
    {
      if (is_array_type(t))
      {
        const array_type2t &arr = to_array_type(t);
        if (!is_nil_expr(arr.array_size))
          worklist.push_back(FrameT{arr.array_size, false});
        t = arr.subtype;
      }
      else if (is_pointer_type(t))
        t = to_pointer_type(t).subtype;
      else
        break;
    }
  }
}

void symex_slicet::scan_array_uses(const expr2tc &expr)
{
  // Same explicit two-color worklist as collect_dependencies, but it writes
  // #index_reads / #array_disqualified instead of #depends, with its own memo
  // (#scanned_cache). Both outputs are insert-only, so a BLACK skip is a no-op
  // and the shared guard prefix is scanned once overall (kept O(N)).
  struct FrameT
  {
    expr2tc expr;
    bool children_done;
  };

  std::unordered_set<const expr2t *> grey_set;
  std::vector<FrameT> worklist{FrameT{expr, false}};
  while (!worklist.empty())
  {
    FrameT frame = std::move(worklist.back());
    worklist.pop_back();
    const expr2tc &cur = frame.expr;
    if (is_nil_expr(cur))
      continue;

    if (frame.children_done)
    {
      grey_set.erase(cur.get());
      scanned_cache.insert(cur.get());
      continue;
    }

    if (scanned_cache.contains(cur.get()))
      continue;
    if (!grey_set.insert(cur.get()).second)
      continue;

    // arr_symbol[constant_index]: record the read index and do NOT treat the
    // array symbol as a wholesale use. We descend only into the index subtree
    // (it may itself contain reads); the source symbol is intentionally left
    // unvisited so it is neither disqualified nor marked BLACK here.
    if (is_index2t(cur))
    {
      const index2t &index = to_index2t(cur);
      if (
        is_symbol2t(index.source_value) && is_constant_int2t(index.index) &&
        !to_constant_int2t(index.index).value.is_negative())
      {
        index_reads[to_symbol2t(index.source_value).get_symbol_name()].insert(
          to_constant_int2t(index.index).value.to_uint64());

        worklist.push_back(FrameT{cur, true});
        worklist.push_back(FrameT{index.index, false});
        continue;
      }
    }

    // Any array-typed symbol reached other than as the source of a constant
    // index read defeats per-index reasoning for that version.
    if (is_symbol2t(cur) && is_array_type(cur->type))
      array_disqualified.insert(to_symbol2t(cur).get_symbol_name());

    worklist.push_back(FrameT{cur, true});
    cur->foreach_operand([&worklist](const expr2tc &e) {
      if (!is_nil_expr(e))
        worklist.push_back(FrameT{e, false});
    });
  }
}

bool symex_slicet::depends_on_tracked(const expr2tc &expr)
{
  // Read-only query; not memoised (depends mutates across steps). Only ever
  // called on shallow exprs (SSA lhs symbol / assume cond), so recursion is
  // safe. No array short-circuit here: the original Add=false path fell
  // through to the operands for index2t.
  bool res = false;
  expr->foreach_operand([this, &res](const expr2tc &e) {
    if (!is_nil_expr(e))
      res |= depends_on_tracked(e);
    return res;
  });

  if (!is_symbol2t(expr))
    return res;

  const symbol2t &s = to_symbol2t(expr);
  return res || no_slice(s) || depends.contains(s.get_symbol_name());
}

bool symex_slicet::reads_sliced(const expr2tc &expr)
{
  // slice_assignment keeps an array version in #depends but drops its stores
  // to indices that no kept step reads, so a read of such an index, or of the
  // whole array, is sliced too.
  auto sliced_symbol = [this](const symbol2t &sym, const size_t *elem) {
    const std::string name = sym.get_symbol_name();
    if (!no_slice(sym) && !depends.contains(name))
      return true;
    if (!is_array_type(sym.type) || array_disqualified.contains(name))
      return false;
    auto reads = index_reads.find(name);
    return !elem || reads == index_reads.end() ||
           !reads->second.contains(*elem);
  };

  // Post-order: a node is decided once its operands are.
  std::vector<std::pair<const expr2tc *, bool>> worklist{{&expr, false}};
  while (!worklist.empty())
  {
    auto [cur, children_done] = worklist.back();
    worklist.pop_back();
    const expr2t *node = cur->get();
    if (sliced_reads.contains(node))
      continue;

    // A constant-index element read, as #scan_array_uses records it.
    if (is_index2t(*cur))
    {
      const index2t &index = to_index2t(*cur);
      if (
        is_symbol2t(index.source_value) && is_constant_int2t(index.index) &&
        !to_constant_int2t(index.index).value.is_negative())
      {
        const size_t elem = to_constant_int2t(index.index).value.to_uint64();
        sliced_reads[node] =
          sliced_symbol(to_symbol2t(index.source_value), &elem);
        continue;
      }
    }

    if (!children_done)
    {
      worklist.emplace_back(cur, true);
      (*cur)->foreach_operand([&worklist](const expr2tc &e) {
        if (!is_nil_expr(e))
          worklist.emplace_back(&e, false);
      });
      continue;
    }

    bool sliced =
      is_symbol2t(*cur) && sliced_symbol(to_symbol2t(*cur), nullptr);
    (*cur)->foreach_operand([this, &sliced](const expr2tc &e) {
      sliced = sliced || (!is_nil_expr(e) && sliced_reads[e.get()]);
    });
    sliced_reads[node] = sliced;
  }
  return sliced_reads[expr.get()];
}

bool symex_slicet::reads_sliced_definition(const expr2tc &expr) const
{
  // Worklist with a visited set: a renamed rhs can share subterms deeply.
  std::unordered_set<const expr2t *> seen;
  std::vector<const expr2tc *> worklist{&expr};
  while (!worklist.empty())
  {
    const expr2tc &cur = *worklist.back();
    worklist.pop_back();
    if (is_nil_expr(cur) || !seen.insert(cur.get()).second)
      continue;
    if (
      is_symbol2t(cur) &&
      sliced_definitions.contains(to_symbol2t(cur).get_symbol_name()))
      return true;
    cur->foreach_operand(
      [&worklist](const expr2tc &op) { worklist.push_back(&op); });
  }
  return false;
}

template <class Step>
void symex_slicet::slice_assert(Step &SSA_step)
{
  scan_array_uses(SSA_step.guard);
  scan_array_uses(SSA_step.cond);
  collect_dependencies(SSA_step.guard);
  collect_dependencies(SSA_step.cond);
}

template <class Step>
void symex_slicet::slice_assume(Step &SSA_step)
{
  if (!slice_assumes)
  {
    scan_array_uses(SSA_step.guard);
    scan_array_uses(SSA_step.cond);
    collect_dependencies(SSA_step.guard);
    collect_dependencies(SSA_step.cond);
    return;
  }

  if (!depends_on_tracked(SSA_step.cond))
  {
    // we don't really need it
    SSA_step.ignore = true;
    ++sliced;
    if (is_symbol2t(SSA_step.cond))
      log_debug(
        "slice",
        "slice ignoring assume symbol {}",
        to_symbol2t(SSA_step.cond).get_symbol_name());
    else
      log_debug("slice", "slice ignoring assume expression");
  }
  else
  {
    // If we need it, add the symbols to dependency
    scan_array_uses(SSA_step.guard);
    scan_array_uses(SSA_step.cond);
    collect_dependencies(SSA_step.guard);
    collect_dependencies(SSA_step.cond);
  }
}

template <class Step>
static bool is_split_field_step(const Step &step)
{
  return step.is_assignment() && is_symbol2t(step.original_lhs) &&
         has_prefix(
           id2string(to_symbol2t(step.lhs).thename),
           id2string(to_symbol2t(step.original_lhs).thename) + "::");
}

template <class Step>
Step *symex_slicet::carry_split_print(Step &step, Step *pending)
{
  if (!is_split_field_step(step))
    return nullptr;
  if (!step.hidden)
    return step.ignore && !is_nil_expr(step.original_rhs) ? &step : nullptr;
  if (
    !pending || step.source.pc != pending->source.pc ||
    step.original_lhs != pending->original_lhs)
    return nullptr;
  if (step.ignore)
    return pending;
  step.hidden = false;
  step.original_rhs = pending->original_rhs;
  scan_array_uses(step.original_rhs);
  collect_dependencies(step.original_rhs);
  return nullptr;
}

template <class Step>
void symex_slicet::slice_assignment(Step &SSA_step)
{
  assert(is_symbol2t(SSA_step.lhs));

  // An array write `arr_n = arr_m with [const_i := v]` whose lhs is tracked is
  // still kept as a step, but the *store* is dropped (rewritten to the identity
  // `arr_n == arr_m`) when index const_i is provably never read — see the kept
  // branch below. Eligibility uses the monotone #index_reads /
  // #array_disqualified maps populated by #scan_array_uses; dropping a store to
  // an unread index is sound (a dead store) and keeps #depends monotone.
  if (!depends_on_tracked(SSA_step.lhs))
  {
    // Keep a nondet call's result for test cases and YAML witnesses.
    if (!slice_nondet)
    {
      if (!get_nondet_symbols(SSA_step.rhs).empty())
      {
        // Without its guard's definition the guard is free, and the trace
        // could show a call on a path that never reaches it. The step is
        // hidden: its index or target can be just as free, so the trace
        // would show a store that never happened.
        scan_array_uses(SSA_step.guard);
        collect_dependencies(SSA_step.guard);
        SSA_step.hidden = true;
        return;
      }
    }

    // we don't really need it
    SSA_step.ignore = true;
    ++sliced;
    if (hide_unconstrained_prints)
      sliced_definitions.insert(to_symbol2t(SSA_step.lhs).get_symbol_name());
    log_debug(
      "slice",
      "slice ignoring assignment to symbol {}",
      to_symbol2t(SSA_step.lhs).get_symbol_name());
  }
  else
  {
    scan_array_uses(SSA_step.guard);

    // bmct::solve_from_loop_entry encodes a kept havoc as this value.
    scan_array_uses(SSA_step.havoc_entry);
    collect_dependencies(SSA_step.havoc_entry);

    const symbol2t &lhs = to_symbol2t(SSA_step.lhs);

    // Dead-store elimination for `lhs = src with [const_i := v]`: if index
    // const_i of this array version is provably never read (not in the
    // per-version read-set and the version is not disqualified), the store is
    // dead. Rewrite the encoded condition to the identity `lhs == src`,
    // dropping the store AND its update value v from dependency collection. If
    // lhs[const_i] is never observed then the reads inside v are dead too, so
    // we deliberately do NOT scan v in that case. Keep SSA_step.rhs unchanged:
    // trace construction may use it to recover the source-level assigned value.
    //
    // The read-set propagation mirrors the original per-index slicer: src
    // inherits lhs's read-set; when a store is KEPT (index const_i is read) the
    // written index is omitted while propagating, since an earlier store to
    // that same index produces a value that this store overwrites. Existing
    // direct reads of src are preserved by inserting into src's current set.
    if (
      is_with2t(SSA_step.rhs) &&
      is_symbol2t(to_with2t(SSA_step.rhs).source_value) &&
      is_constant_int2t(to_with2t(SSA_step.rhs).update_field) &&
      !to_constant_int2t(to_with2t(SSA_step.rhs).update_field)
         .value.is_negative())
    {
      const with2t &with = to_with2t(SSA_step.rhs);
      const expr2tc src = with.source_value;
      const expr2tc update_value = with.update_value;
      const std::string lhs_name = lhs.get_symbol_name();
      const std::string src_name = to_symbol2t(src).get_symbol_name();
      const size_t idx = to_constant_int2t(with.update_field).value.to_uint64();

      const bool disq =
        keep_dead_stores || array_disqualified.contains(lhs_name);
      if (!disq && !index_reads[lhs_name].contains(idx))
      {
        // Dead store: encode identity, but leave rhs as the original WITH for
        // counterexample reconstruction.
        log_debug(
          "slice",
          "slice dropping dead store to array {} at index {}",
          src_name,
          idx);
        SSA_step.cond = equality2tc(SSA_step.lhs, src);

        // src inherits lhs's reads (monotone — over-approximate, never erase).
        index_reads[src_name].insert(
          index_reads[lhs_name].begin(), index_reads[lhs_name].end());

        collect_dependencies(SSA_step.guard);
        collect_dependencies(src);
        return;
      }

      // Store kept: v is live, scan it for reads. src inherits lhs's reads
      // except for the overwritten index. Do not assign the set wholesale:
      // src may also have direct downstream reads already recorded.
      scan_array_uses(update_value);
      auto &src_reads = index_reads[src_name];
      for (const auto read_index : index_reads[lhs_name])
        if (read_index != idx)
          src_reads.insert(read_index);
      if (disq)
        array_disqualified.insert(src_name);
    }
    else
      scan_array_uses(SSA_step.rhs);

    collect_dependencies(SSA_step.guard);
    collect_dependencies(SSA_step.rhs);

    // NB: the historic depends.erase(lhs) is intentionally NOT performed.
    // Slicing is monotone backward reachability — keeping the erase out leaves
    // the sliced-step set byte-identical (verified) while keeping #depends
    // monotone, the precondition for the collected_cache memo to be sound.
  }
}

template <class Step>
void symex_slicet::slice_renumber(Step &SSA_step)
{
  assert(is_symbol2t(SSA_step.lhs));

  if (!depends_on_tracked(SSA_step.lhs))
  {
    // we don't really need it
    SSA_step.ignore = true;
    ++sliced;
    log_debug(
      "slice",
      "slice ignoring renumbering symbol {}",
      to_symbol2t(SSA_step.lhs).get_symbol_name());
  }

  // Don't collect the symbol; this insn has no effect on dependencies.
}

template <class Step>
void symex_slicet::slice_event(Step &SSA_step)
{
  scan_array_uses(SSA_step.guard);
  collect_dependencies(SSA_step.guard);
  // The memory model reads an access's footprint, whose index may name a
  // value that symex defines after the constraints it heads the formula with,
  // and its race claims read when an access touches its object.
  for (const expr2tc &e : {SSA_step.original_lhs, SSA_step.original_rhs})
    if (!is_nil_expr(e))
    {
      scan_array_uses(e);
      collect_dependencies(e);
    }
  // A read of an array observes all of it, so no element store is dead; a
  // join on a symbolic thread id may read an element of the ids' array.
  if (
    SSA_step.type == symex_targett::SHARED_WRITE ||
    SSA_step.type == symex_targett::JOIN)
  {
    scan_array_uses(SSA_step.lhs);
    collect_dependencies(SSA_step.lhs);
  }
}

template <class Step>
void symex_slicet::slice_step(Step &step)
{
  // The memory layout reads every element of __ESBMC_alloc to let an object
  // reuse a freed one's address, though no step names it (#13338).
  if (
    address_read && step.is_assignment() &&
    to_symbol2t(step.lhs).thename == "c:@__ESBMC_alloc")
  {
    const std::string name = to_symbol2t(step.lhs).get_symbol_name();
    depends.insert(name);
    array_disqualified.insert(name);
  }

  switch (step.type)
  {
  case symex_targett::ASSIGNMENT:
    slice_assignment(step);
    break;
  case symex_targett::ASSUME:
    slice_assume(step);
    break;
  case symex_targett::ASSERT:
    slice_assert(step);
    break;
  case symex_targett::RENUMBER:
    slice_renumber(step);
    break;
  case symex_targett::HALT:
  case symex_targett::SHARED_READ:
  case symex_targett::SHARED_WRITE:
  case symex_targett::SPAWN:
  case symex_targett::JOIN:
  case symex_targett::ATOMIC_BEGIN:
  case symex_targett::ATOMIC_END:
  case symex_targett::LOCK:
  case symex_targett::UNLOCK:
  case symex_targett::BUSY:
  case symex_targett::RDLOCK:
  case symex_targett::RDBUSY:
    slice_event(step);
    break;
  case symex_targett::OUTPUT:
  case symex_targett::SKIP:
  case symex_targett::BREANCHING:
    break;
  }
}

template <class Steps>
bool symex_slicet::run_on(Steps &eq)
{
  // The slicer object is reused across equations (e.g. incremental-bmc /
  // k-induction run it once per produced formula). Each formula must be
  // sliced independently, so clear all per-equation state up front.
  // (Previously only `sliced` was reset, leaking `depends` across equations.)
  sliced = 0;
  depends.clear();
  // A pointer made from an integer can name an object allocated later, so the
  // reverse pass would drop the frees in between before it meets the cast.
  address_read = makes_pointer(eq);
  collected_cache.clear();
  index_reads.clear();
  array_disqualified.clear();
  scanned_cache.clear();
  sliced_reads.clear();
  sliced_definitions.clear();

  fine_timet algorithm_start = current_time();
  typename Steps::value_type *sliced_print = nullptr;
  for (auto &step : boost::adaptors::reverse(eq))
  {
    if (step.ignore)
      continue;
    slice_step(step);
    if (hide_unconstrained_prints)
      sliced_print = carry_split_print(step, sliced_print);
  }
  // A branching step only steers the witness, so its guard and cond are not
  // dependencies. Where they read a value the slicer removed, the model's
  // value for it is arbitrary and the waypoint may be infeasible (#9884):
  // drop the step rather than keep that definition.
  for (auto &step : eq)
    if (
      step.is_branching() && !step.ignore &&
      (reads_sliced(step.guard) || reads_sliced(step.cond)))
      step.ignore = true;
  // A split struct's whole write prints a right-hand side its kept field
  // steps may not read. Where that reads a definition the slicer removed,
  // the model's value for it is arbitrary (#10801): hide the step.
  if (hide_unconstrained_prints)
    for (auto &step : eq)
      if (
        step.is_assignment() && !step.ignore && !step.hidden &&
        reads_sliced_definition(step.original_rhs))
        step.hidden = true;
  fine_timet algorithm_stop = current_time();
  log_status(
    "Slicing time: {}s (removed {} assignments)",
    time2string(algorithm_stop - algorithm_start),
    sliced);
  return true;
}

bool symex_slicet::run(symex_target_equationt::SSA_stepst &eq)
{
  return run_on(eq);
}

bool symex_slicet::run(std::vector<symex_target_equationt::sliced_stept> &eq)
{
  return run_on(eq);
}

/**
 * Naive slicer: slice every step after the last assertion
 * @param steps SSA steps to be sliced
 * @return always true; the number of ignored steps is reported via ignored()
 */
bool simple_slice::run(symex_target_equationt::SSA_stepst &steps)
{
  sliced = 0;
  fine_timet algorithm_start = current_time();
  // just find the last assertion
  symex_target_equationt::SSA_stepst::iterator last_assertion = steps.end();

  for (symex_target_equationt::SSA_stepst::iterator it = steps.begin();
       it != steps.end();
       ++it)
    if (it->is_assert())
      last_assertion = it;

  // slice away anything after it
  symex_target_equationt::SSA_stepst::iterator s_it = last_assertion;

  if (s_it != steps.end())
    for (++s_it; s_it != steps.end(); ++s_it)
    {
      s_it->ignore = true;
      ++sliced;
    }

  fine_timet algorithm_stop = current_time();
  log_status(
    "Slicing time: {}s (removed {} assignments)",
    time2string(algorithm_stop - algorithm_start),
    sliced);

  return true;
}

template <class Steps>
bool claim_slicer::run_on(Steps &steps)
{
  sliced = 0;
  claim_after_invariant_havoc = false;
  fine_timet algorithm_start = current_time();
  size_t counter = 1;
  bool seen_invariant_havoc = false;
  for (auto it = steps.begin(); it != steps.end(); ++it)
  {
    // Symex emits a linear trace, so once the loop-invariant schema's havoc
    // has run every later claim on it is in the abstract state.
    if (it->is_assignment() && it->source.pc->loop_invariant_havoc)
      seen_invariant_havoc = true;

    // just find the next assertion
    if (it->is_assert())
    {
      if (counter++ == claim_to_keep) // this is the assertion that we should
                                      // not skip!
      {
        it->ignore = false;
        if (!is_goto_cov)
          // obtain the guard info from the assertions
          claim_msg = from_expr(ns, "", it->source.pc->guard);
        else
          // in goto-coverage mode, the assertions are converted to assert(0）
          // the original guards are stored in comment.
          claim_msg = id2string(it->comment);
        claim_loc = it->source.pc->location.as_string();
        claim_property = it->source.pc->location.property().as_string();
        claim_comment = id2string(it->comment);
        claim_location = it->source.pc->location;
        claim_cstr = claim_comment + " at " + claim_loc;
        claim_key =
          is_goto_cov
            ? claim_cstr
            : property_key(*it->source.pc, claim_comment, it->pointer);
        claim_ploc =
          property_location(*it->source.pc, claim_comment, it->pointer);
        claim_instruction = &*it->source.pc;
        claim_instance = it->instance;
        claim_after_invariant_havoc = seen_invariant_havoc;
        continue;
      }

      it->ignore = true;
      ++sliced;
    }
  }

  fine_timet algorithm_stop = current_time();
  if (show_slice_info)
    log_status(
      "Slicing for Claim {} ({}s)",
      claim_msg,
      time2string(algorithm_stop - algorithm_start));
  else
    log_debug(
      "c++",
      "Slicing for Claim {} ({}s)",
      claim_msg,
      time2string(algorithm_stop - algorithm_start));

  return true;
}

bool claim_slicer::run(symex_target_equationt::SSA_stepst &steps)
{
  return run_on(steps);
}

bool claim_slicer::run(std::vector<symex_target_equationt::sliced_stept> &steps)
{
  return run_on(steps);
}

std::vector<expr2tc> symex_slicet::get_nondet_symbols(const expr2tc &expr)
{
  switch (expr->expr_id)
  {
  case expr2t::constant_struct_id:
  case expr2t::constant_union_id:
  case expr2t::constant_array_id:
  {
    std::vector<expr2tc> symbols;
    expr->foreach_operand([&symbols](const expr2tc &member) {
      std::vector<expr2tc> nested = get_nondet_symbols(member);
      symbols.insert(symbols.end(), nested.begin(), nested.end());
    });
    return symbols;
  }

  // e.g. an element of an array of structs: `arr WITH [1:={ .a=nondet0 }]`
  case expr2t::with_id:
    return get_nondet_symbols(to_with2t(expr).update_value);

  // e.g. a store through a pointer whose targets hold struct literals:
  // `SAME-OBJECT(p, &g1) ? { .a=0, .b=nondet1 } : { .a=0, .b=0 }` (#10332)
  case expr2t::if_id:
  {
    std::vector<expr2tc> symbols = get_nondet_symbols(to_if2t(expr).true_value);
    return symbols.empty() ? get_nondet_symbols(to_if2t(expr).false_value)
                           : symbols;
  }

  default:
  {
    expr2tc symbol = get_nondet_symbol(expr);
    if (
      symbol && has_prefix(to_symbol2t(symbol).thename.as_string(), "nondet$"))
      return {symbol};
    return {};
  }
  }
}

// Recursively try to extract the nondet symbol of an expression
expr2tc symex_slicet::get_nondet_symbol(const expr2tc &expr)
{
  switch (expr->expr_id)
  {
  case expr2t::symbol_id:
    return expr;

  case expr2t::with_id:
    return get_nondet_symbol(to_with2t(expr).update_value);

  case expr2t::byte_extract_id:
    return get_nondet_symbol(to_byte_extract2t(expr).source_value);

  // e.g. `x[i] = __VERIFIER_nondet_int()` on a VLA is encoded byte-wise
  case expr2t::byte_update_id:
    return get_nondet_symbol(to_byte_update2t(expr).update_value);

  case expr2t::typecast_id:
    return get_nondet_symbol(to_typecast2t(expr).from);

  case expr2t::bitcast_id:
    return get_nondet_symbol(to_bitcast2t(expr).from);

  case expr2t::if_id:
  {
    // TODO: I am not sure whether it is possible for both sides to have inputs
    // Might ask the solver for this
    auto side_1 = get_nondet_symbol(to_if2t(expr).true_value);
    auto side_2 = get_nondet_symbol(to_if2t(expr).false_value);
    return side_1 ? side_1 : side_2;
  }
  default:
    return expr2tc();
  }
}
