#include <goto-symex/equation/memory_model_sc.h>
#include <irep2/irep2_utils.h>
#include <util/config/config.h>
#include <util/expr/type_byte_size.h>
#include <util/symtab/symbol.h>

#include <algorithm>
#include <bit>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace
{
/// The elements and fields \p footprint names, from the object outwards.
std::vector<expr2tc> access_path(expr2tc footprint)
{
  std::vector<expr2tc> path;
  while (!is_nil_expr(footprint) &&
         (is_index2t(footprint) || is_member2t(footprint)))
  {
    path.push_back(footprint);
    footprint = is_index2t(footprint) ? to_index2t(footprint).source_value
                                      : to_member2t(footprint).source_value;
  }
  std::reverse(path.begin(), path.end());
  return path;
}

/// Whether \p e indexes an array of bytes with a value of another type: its
/// index is a byte offset, and it covers the bytes of its type from there.
bool is_byte_view(const expr2tc &e)
{
  return is_index2t(e) && is_array_type(to_index2t(e).source_value) &&
         to_array_type(to_index2t(e).source_value->type).subtype != e->type;
}

/// The first byte and the size of what \p path names from \p from on, where
/// path[from] indexes an array of bytes.
std::pair<expr2tc, BigInt>
byte_range(const std::vector<expr2tc> &path, size_t from)
{
  const type2tc offset = get_int64_type();
  expr2tc start = typecast2tc(offset, to_index2t(path[from]).index);
  for (size_t i = from + 1; i < path.size(); ++i)
  {
    const BigInt step = is_member2t(path[i])
                          ? member_offset(
                              to_member2t(path[i]).source_value->type,
                              to_member2t(path[i]).member)
                          : type_byte_size(path[i]->type);
    const expr2tc distance =
      is_member2t(path[i]) ? constant_int2tc(offset, step)
                           : mul2tc(
                               offset,
                               typecast2tc(offset, to_index2t(path[i]).index),
                               constant_int2tc(offset, step));
    start = add2tc(offset, start, distance);
  }
  return {start, type_byte_size(path.back()->type)};
}

/// When the byte ranges two access paths name from \p from on meet.
expr2tc bytes_meet(
  const std::vector<expr2tc> &pa,
  const std::vector<expr2tc> &pb,
  size_t from)
{
  const type2tc offset = get_int64_type();
  const auto [start_a, size_a] = byte_range(pa, from);
  const auto [start_b, size_b] = byte_range(pb, from);
  return and2tc(
    lessthan2tc(
      start_a, add2tc(offset, start_b, constant_int2tc(offset, size_b))),
    lessthan2tc(
      start_b, add2tc(offset, start_a, constant_int2tc(offset, size_a))));
}

/// When two accesses to one object touch a common byte: a nil footprint is
/// the whole object.
expr2tc overlap(const expr2tc &a, const expr2tc &b)
{
  const std::vector<expr2tc> pa = access_path(a);
  const std::vector<expr2tc> pb = access_path(b);
  std::vector<expr2tc> same;
  for (size_t i = 0; i < std::min(pa.size(), pb.size()); ++i)
  {
    if (is_member2t(pa[i]) && is_member2t(pb[i]))
    {
      if (to_member2t(pa[i]).member == to_member2t(pb[i]).member)
        continue;
      // A union's members share its first byte.
      if (is_union_type(to_member2t(pa[i]).source_value->type))
        break;
      return gen_false_expr();
    }
    else if (
      is_index2t(pa[i]) && is_index2t(pb[i]) &&
      (is_byte_view(pa[i]) || is_byte_view(pb[i])))
    {
      same.push_back(bytes_meet(pa, pb, i));
      break;
    }
    else if (is_index2t(pa[i]) && is_index2t(pb[i]))
    {
      expr2tc ia = to_index2t(pa[i]).index;
      expr2tc ib = to_index2t(pb[i]).index;
      if (ia->type != ib->type)
      {
        ia = typecast2tc(get_int64_type(), ia);
        ib = typecast2tc(get_int64_type(), ib);
      }
      same.push_back(equality2tc(ia, ib));
    }
    else
      break;
  }
  return conjunction(same);
}

/// \p footprint with its object replaced by \p value; a nil footprint is the
/// whole object.
expr2tc rebase(expr2tc footprint, const expr2tc &value)
{
  if (is_nil_expr(footprint))
    return value;
  expr2tc *e = &footprint;
  expr2tc *outer = nullptr;
  while (is_index2t(*e) || is_member2t(*e))
  {
    outer = e;
    e = is_index2t(*e) ? &to_index2t(*e).source_value
                       : &to_member2t(*e).source_value;
  }
  *e = value;
  if (outer && is_byte_view(*outer))
  {
    // Bytes of the array itself: the solver takes no byte_extract of an array.
    const expr2tc &first = to_index2t(*outer).index;
    const bool big = config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN;
    const BigInt size = type_byte_size((*outer)->type);
    expr2tc bytes;
    for (BigInt k = 0; k < size; ++k)
    {
      const expr2tc byte = bitcast2tc(
        get_uint8_type(),
        index2tc(
          to_array_type(value->type).subtype,
          value,
          add2tc(first->type, first, constant_int2tc(first->type, k))));
      const type2tc width = get_uint_type((k.to_uint64() + 1) * 8);
      bytes = !bytes ? byte
              : big  ? concat2tc(width, bytes, byte)
                     : concat2tc(width, byte, bytes);
    }
    *outer = bitcast2tc((*outer)->type, bytes);
  }
  return footprint;
}
} // namespace

irep_idt
memory_model_sct::object_of(const symex_target_equationt::SSA_stept &step)
{
  const symbol2t &sym = to_symbol2t(step.lhs);
  // Each declaration of a local a thread points to is an object of its own.
  if (
    sym.rlevel != symbol_renaming_level::level1 &&
    sym.rlevel != symbol_renaming_level::level2)
    return sym.thename;
  return to_symbol2t(symbol2tc(
                       sym.type,
                       sym.thename,
                       symbol_renaming_level::level1,
                       sym.level1_num,
                       0,
                       sym.thread_num,
                       0))
    .get_symbol_name();
}

unsigned
memory_model_sct::thread_of(const symex_target_equationt::SSA_stept &step)
{
  return to_constant_int2t(step.lhs).value.to_uint64();
}

const expr2tc &
memory_model_sct::value_read(const symex_target_equationt::SSA_stept &step)
{
  return step.type == symex_targett::SHARED_WRITE ? step.rhs : step.lhs;
}

expr2tc memory_model_sct::same_value(const expr2tc &a, const expr2tc &b)
{
  if (is_struct_type(a->type))
  {
    const struct_type2t &type = to_struct_type(a->type);
    std::vector<expr2tc> fields;
    fields.reserve(type.members.size());
    for (size_t i = 0; i < type.members.size(); ++i)
      fields.push_back(same_value(
        member2tc(type.members[i], a, type.member_names[i]),
        member2tc(type.members[i], b, type.member_names[i])));
    return conjunction(fields);
  }
  if (!is_array_type(a->type))
    return equality2tc(a, b);
  const array_type2t &type = to_array_type(a->type);
  if (type.size_is_infinite || !is_constant_int2t(type.array_size))
    return equality2tc(a, b);

  const uint64_t size = to_constant_int2t(type.array_size).value.to_uint64();
  std::vector<expr2tc> elems;
  for (uint64_t i = 0; i < size; ++i)
  {
    const expr2tc idx = constant_int2tc(index_type2(), BigInt(i));
    elems.push_back(same_value(
      index2tc(type.subtype, a, idx), index2tc(type.subtype, b, idx)));
  }
  return conjunction(elems);
}

/// The threads \p join may wait for, each with the condition that its id
/// names that thread.
memory_model_sct::joinedt
memory_model_sct::joined(const symex_target_equationt::SSA_stept &join) const
{
  if (is_constant_int2t(join.lhs))
    return {{gen_true_expr(), thread_of(join)}};
  joinedt result;
  for (unsigned k : threads)
    if (k != join.source.thread_nr)
      result.emplace_back(
        equality2tc(join.lhs, constant_int2tc(join.lhs->type, BigInt(k))), k);
  return result;
}

bool memory_model_sct::run(symex_target_equationt::SSA_stepst &steps)
{
  start(steps);
  if (deadlocks)
    uncut = cuts_not_reached();
  program_order();
  write_order();
  read_from();
  thread_order();
  atomic_sections();
  mutexes();
  checked_unlocks();
  if (races)
    data_races();
  if (deadlocks)
  {
    reached_claims_only(steps);
    claim_no_deadlock();
  }

  n_claims = claims.size();
  steps.splice(steps.begin(), constraints);
  steps.splice(steps.end(), claims);
  return true;
}

void memory_model_sct::start(symex_target_equationt::SSA_stepst &steps)
{
  events.clear();
  threads.clear();
  per_thread.clear();
  reads.clear();
  writes.clear();
  spawns.clear();
  joins.clear();
  locks.clear();
  unlocks.clear();
  busy.clear();
  rwlocks.clear();
  trylocks.clear();
  in_atomic.clear();
  constraints.clear();
  claims.clear();

  for (const auto &step : steps)
    if (step.is_event() && !step.ignore)
      threads.insert(step.source.thread_nr);
  if (!deadlocks)
    block_on_halted_joins(steps);
  collect(steps);
}

void memory_model_sct::collect(symex_target_equationt::SSA_stepst &steps)
{
  size_t n_events = 0;
  for (const auto &step : steps)
    n_events += step.is_event() && !step.ignore;
  // Wide enough for one clock value per event plus the deadlock check's stop
  // time above all of them.
  clock_type =
    get_uint_type(std::max<size_t>(1, std::bit_width(clock_values(n_events))));

  for (auto &step : steps)
  {
    if (!step.is_event() || step.ignore)
      continue;

    const size_t id = events.size();
    step.cond = symbol2tc(clock_type, "__ESBMC_po_clock$" + std::to_string(id));
    events.push_back({&step, step.cond});
    per_thread[step.source.thread_nr].push_back(id);

    switch (step.type)
    {
    case symex_targett::SHARED_READ:
      reads[object_of(step)].push_back(id);
      break;
    case symex_targett::SHARED_WRITE:
      writes[object_of(step)].push_back(id);
      if (!is_nil_expr(step.rhs))
        reads[object_of(step)].push_back(id);
      break;
    case symex_targett::SPAWN:
      spawns.push_back(id);
      break;
    case symex_targett::JOIN:
      joins.push_back(id);
      break;
    case symex_targett::RDLOCK:
      rwlocks.insert(object_of(step));
      [[fallthrough]];
    case symex_targett::LOCK:
      locks[object_of(step)].push_back(id);
      break;
    case symex_targett::UNLOCK:
      unlocks[object_of(step)].push_back(id);
      break;
    case symex_targett::RDBUSY:
      rwlocks.insert(object_of(step));
      [[fallthrough]];
    case symex_targett::BUSY:
    {
      busy[object_of(step)].push_back(id);
      // A trylock records its LOCK or RDLOCK right before its BUSY.
      const std::vector<size_t> &mine = per_thread[step.source.thread_nr];
      trylocks.insert(mine[mine.size() - 2]);
      break;
    }
    default:
      break;
    }
  }
}

namespace
{
struct haltst
{
  std::map<unsigned, std::vector<expr2tc>> halts;
  std::map<unsigned, std::vector<std::pair<expr2tc, unsigned>>> joins;
  std::map<unsigned, expr2tc> stuck;
  std::set<unsigned> visiting;
  bool assumed = false;

  /// When \p thread never ends: it halts at an unwinding bound, or it joins
  /// a thread that never ends. Threads that join one another in a cycle wait
  /// forever, so a revisit counts as never ending. A value computed under
  /// that assumption holds only for this start and is not kept.
  expr2tc never_ends(unsigned thread)
  {
    if (auto it = stuck.find(thread); it != stuck.end())
      return it->second;
    if (!visiting.insert(thread).second)
    {
      assumed = true;
      return gen_true_expr();
    }
    const bool outer = std::exchange(assumed, false);
    std::vector<expr2tc> all = halts[thread];
    for (const auto &[guard, joined] : joins[thread])
      all.push_back(and2tc(guard, never_ends(joined)));
    expr2tc result = all.empty() ? gen_false_expr() : disjunction(all);
    visiting.erase(thread);
    if (!assumed)
      stuck[thread] = result;
    assumed |= outer;
    return result;
  }
};
} // namespace

/// A join on a thread that never ends does not return: the joining thread's
/// later events, and those of the threads it spawns later, do not happen and
/// their claims hold.
void memory_model_sct::block_on_halted_joins(
  symex_target_equationt::SSA_stepst &steps) const
{
  haltst h;
  for (const auto &step : steps)
  {
    if (step.ignore)
      continue;
    if (step.type == symex_targett::HALT)
      h.halts[step.source.thread_nr].push_back(step.guard);
    else if (step.type == symex_targett::JOIN)
      for (const auto &[names, k] : joined(step))
        h.joins[step.source.thread_nr].emplace_back(
          and2tc(step.guard, names), k);
  }
  bool any_stuck = false;
  for (const auto &[thread, unused] : h.joins)
    any_stuck |= !is_false(h.never_ends(thread));
  for (const auto &[thread, unused] : h.halts)
    any_stuck |= !is_false(h.never_ends(thread));
  if (!any_stuck)
    return;

  std::map<unsigned, expr2tc> blocked;
  for (auto &step : steps)
  {
    if (step.ignore || !(step.is_event() || step.is_assert()))
      continue;
    expr2tc &now = blocked.try_emplace(step.source.thread_nr, gen_false_expr())
                     .first->second;
    if (step.is_assert())
    {
      step.cond = or2tc(now, step.cond);
      if (!is_nil_expr(step.cond_neg))
        step.cond_neg = and2tc(not2tc(now), step.cond_neg);
      continue;
    }
    switch (step.type)
    {
    case symex_targett::JOIN:
      // A join that never returns blocks from the join itself.
      for (const auto &[names, k] : joined(step))
        now = or2tc(now, conjunction({step.guard, names, h.never_ends(k)}));
      break;
    case symex_targett::SPAWN:
      // A thread spawned after its spawner blocks never starts (#11730).
      // Symex records the spawned thread's steps after the spawn.
      blocked.emplace(thread_of(step), now);
      break;
    default:
      break;
    }
    step.guard = and2tc(step.guard, not2tc(now));
  }
}

void memory_model_sct::program_order()
{
  for (const auto &[thread, ids] : per_thread)
    for (size_t i = 1; i < ids.size(); ++i)
      constrain(before(ids[i - 1], ids[i]), events[ids[i]]);
}

void memory_model_sct::write_order()
{
  for (const auto &[object, ids] : writes)
    for (size_t i = 0; i < ids.size(); ++i)
      for (size_t j = i + 1; j < ids.size(); ++j)
        if (!same_thread(ids[i], ids[j]))
          constrain(
            notequal2tc(events[ids[i]].clock, events[ids[j]].clock),
            events[ids[j]]);
}

void memory_model_sct::read_from()
{
  for (const auto &[object, read_ids] : reads)
  {
    auto it = writes.find(object);
    // With no write to read from, the read keeps its unconstrained value.
    if (it == writes.end())
      continue;
    const std::vector<size_t> &write_ids = it->second;
    if (is_private(read_ids, write_ids))
    {
      private_read_from(read_ids, write_ids);
      continue;
    }

    const bool by_part = written_whole_first(write_ids);
    for (size_t r : read_ids)
      read_from(r, write_ids, by_part);
  }
}

/// A read of one element or field sees the latest write that touches it.
/// Writes to other parts are updates that carry it over, and the whole write
/// first in the object's writes touches every part.
void memory_model_sct::read_from(
  size_t r,
  const std::vector<size_t> &write_ids,
  bool by_part)
{
  const eventt &read = events[r];
  const expr2tc part = by_part ? part_read(*read.step) : expr2tc();
  const expr2tc value =
    is_nil_expr(part) ? value_read(*read.step) : rebase(part, read.step->lhs);

  std::vector<expr2tc> choices;
  for (size_t w : write_ids)
  {
    // A thread never reads its own later write, nor an update its own.
    if (same_thread(w, r) && w >= r)
      continue;
    const expr2tc touched = touches(w, part);
    if (is_false(touched))
      continue;

    const eventt &write = events[w];
    expr2tc rf = symbol2tc(
      get_bool_type(),
      "__ESBMC_po_rf$" + std::to_string(w) + "$" + std::to_string(r));
    choices.push_back(rf);

    constrain(
      implies2tc(
        rf,
        conjunction(
          {write.step->guard,
           touched,
           same_value(value, rebase(part, write.step->lhs)),
           before(w, r)})),
      read);

    // From-read: a write ordered after the one read from comes after the
    // read too, so the read sees the latest write. For an update this
    // also keeps every other write out from between the two.
    for (size_t later : write_ids)
    {
      const expr2tc later_touched = touches(later, part);
      if (later == w || later == r || is_false(later_touched))
        continue;
      constrain(
        implies2tc(
          conjunction(
            {rf, events[later].step->guard, later_touched, before(w, later)}),
          before(r, later)),
        read);
    }
  }

  if (!choices.empty())
    constrain(implies2tc(read.step->guard, disjunction(choices)), read);
}

/// When write \p w touches \p part: always, for the whole object.
expr2tc memory_model_sct::touches(size_t w, const expr2tc &part) const
{
  if (is_nil_expr(part))
    return gen_true_expr();
  expr2tc common = overlap(events[w].step->original_lhs, part);
  simplify(common);
  return common;
}

/// The element or field a plain read names, or nil for a read of the whole
/// object.
expr2tc
memory_model_sct::part_read(const symex_target_equationt::SSA_stept &step) const
{
  if (step.type != symex_targett::SHARED_READ)
    return expr2tc();
  const expr2tc &footprint = step.original_lhs;
  return !is_nil_expr(footprint) &&
             (is_index2t(footprint) || is_member2t(footprint))
           ? footprint
           : expr2tc();
}

/// Whether the first write to an object writes all of it, unconditionally:
/// the initialiser does, so every part has a write to read from.
bool memory_model_sct::written_whole_first(
  const std::vector<size_t> &write_ids) const
{
  const symex_target_equationt::SSA_stept &first =
    *events[write_ids.front()].step;
  expr2tc guard = first.guard;
  simplify(guard);
  return is_nil_expr(first.original_lhs) && is_true(guard);
}

/// One thread alone accesses the object, apart from writes its spawner makes
/// before spawning it, so program order fixes each read's write: the latest
/// earlier write that happens, the spawner's first. No reads-from choice and
/// no from-read constraint is needed.
void memory_model_sct::private_read_from(
  const std::vector<size_t> &read_ids,
  const std::vector<size_t> &write_ids)
{
  for (size_t r : read_ids)
  {
    expr2tc latest;
    std::vector<expr2tc> happened;
    std::vector<size_t> earlier;
    std::copy_if(
      write_ids.begin(),
      write_ids.end(),
      std::back_inserter(earlier),
      [&](size_t w) { return !same_thread(w, r); });
    std::copy_if(
      write_ids.begin(),
      write_ids.end(),
      std::back_inserter(earlier),
      [&](size_t w) { return same_thread(w, r) && w < r; });
    for (size_t w : earlier)
    {
      const symex_target_equationt::SSA_stept &write = *events[w].step;
      happened.push_back(write.guard);
      latest = is_nil_expr(latest)
                 ? write.lhs
                 : if2tc(write.lhs->type, write.guard, write.lhs, latest);
    }
    if (happened.empty())
      continue;
    const eventt &read = events[r];
    constrain(
      implies2tc(
        read.step->guard,
        and2tc(
          disjunction(happened), same_value(value_read(*read.step), latest))),
      read);
  }
}

void memory_model_sct::thread_order()
{
  for (size_t s : spawns)
  {
    auto it = per_thread.find(thread_of(*events[s].step));
    if (it != per_thread.end())
      constrain(
        implies2tc(events[s].step->guard, before(s, it->second.front())),
        events[s]);
  }

  for (size_t j : joins)
    for (const auto &[names, k] : joined(*events[j].step))
      if (auto it = per_thread.find(k); it != per_thread.end())
      {
        std::vector<expr2tc> returns{events[j].step->guard, names};
        // A join the prefix stops before has not returned.
        if (deadlocks)
          returns.push_back(done(j));
        constrain(
          implies2tc(conjunction(returns), before(it->second.back(), j)),
          events[j]);
      }
}

void memory_model_sct::atomic_sections()
{
  for (const auto &[thread, ids] : per_thread)
  {
    unsigned depth = 0;
    size_t begin = 0;
    for (size_t id : ids)
    {
      const symex_targett::step_typet type = events[id].step->type;
      if (type == symex_targett::ATOMIC_BEGIN && depth++ == 0)
        begin = id;
      else if (type == symex_targett::ATOMIC_END && depth > 0 && --depth == 0)
        isolate(begin, id);
      else if (type == symex_targett::HALT && depth > 0 && !deadlocks)
        halt_inside(begin, id);
      else if (depth > 0)
        in_atomic.insert(id);
    }
    // A section still open when its thread ends lasts to the thread's end.
    if (depth > 0)
      isolate(begin, ids.back());
  }
}

void memory_model_sct::isolate(size_t begin, size_t end)
{
  for (size_t other = 0; other < events.size(); ++other)
    if (!same_thread(other, begin))
      constrain(
        implies2tc(
          events[begin].step->guard,
          or2tc(before(other, begin), before(end, other))),
        events[begin]);
}

/// A thread that halts inside an atomic section never leaves it, so every
/// other event comes before the section.
void memory_model_sct::halt_inside(size_t begin, size_t halt)
{
  for (size_t other = 0; other < events.size(); ++other)
    if (!same_thread(other, begin))
      constrain(
        implies2tc(
          conjunction({events[halt].step->guard, events[other].step->guard}),
          before(other, begin)),
        events[halt]);
}

void memory_model_sct::mutexes()
{
  for (const auto &[mutex, lock_ids] : locks)
  {
    const std::vector<size_t> &unlock_ids = unlocks[mutex];
    const bool rwlock = rwlocks.contains(mutex);
    auto is_read = [this](size_t id) {
      return events[id].step->type == symex_targett::RDLOCK;
    };
    for (size_t taken : lock_ids)
      for (size_t later : lock_ids)
      {
        if (taken == later || (is_read(taken) && is_read(later)))
          continue;
        if (taken < later && !same_thread(taken, later))
        {
          expr2tc apart = implies2tc(
            on_same_mutex(taken, later, {}),
            notequal2tc(events[taken].clock, events[later].clock));
          simplify(apart);
          constrain(apart, events[later]);
        }

        // The false seed: disjunction() of nothing is true.
        std::vector<expr2tc> releases{gen_false_expr()};
        for (size_t u : unlock_ids)
          if (!rwlock || same_thread(taken, u))
            releases.push_back(on_same_mutex(
              taken,
              u,
              {events[u].step->guard, before(taken, u), before(u, later)}));
        std::vector<expr2tc> both{
          events[taken].step->guard,
          events[later].step->guard,
          before(taken, later)};
        if (deadlocks)
          both.push_back(done(later));
        constrain(
          implies2tc(on_same_mutex(taken, later, both), disjunction(releases)),
          events[later]);
      }
  }

  for (const auto &[mutex, busy_ids] : busy)
    for (size_t b : busy_ids)
      constrain(
        implies2tc(
          events[b].step->guard,
          held(
            mutex,
            b,
            [this, b](size_t e) { return before(e, b); },
            events[b].step->type == symex_targett::RDBUSY)),
        events[b]);
}

/// The conjunction of \p conds and, if lock events \p a and \p b name a
/// heap object's mutexes, that their offsets are equal.
expr2tc memory_model_sct::on_same_mutex(
  size_t a,
  size_t b,
  std::vector<expr2tc> conds) const
{
  const expr2tc &x = events[a].step->original_lhs;
  const expr2tc &y = events[b].step->original_lhs;
  if (!is_nil_expr(x) && !is_nil_expr(y))
  {
    expr2tc same = equality2tc(x, y);
    simplify(same);
    if (!is_true(same))
      conds.push_back(same);
  }
  return conjunction(conds);
}

/// --lock-order-check: an unlock that carries a symbol in its rhs defines it
/// as whether its mutex is held.
void memory_model_sct::checked_unlocks()
{
  // With deadlocks, events past the stop time do not happen, wherever their
  // clocks fall.
  for (const auto &[mutex, unlock_ids] : unlocks)
    for (size_t u : unlock_ids)
      if (const expr2tc &is_held = events[u].step->rhs; !is_nil_expr(is_held))
      {
        const auto earlier = [this, u](size_t e) {
          return deadlocks ? and2tc(done(e), before(e, u)) : before(e, u);
        };
        constrain(
          equality2tc(is_held, held(mutex, u, earlier, false)), events[u]);
      }
}

void memory_model_sct::data_races()
{
  for (const auto &[object, write_ids] : writes)
  {
    // The __ESBMC_po_ objects are the encoding's, not the program's memory.
    if (
      is_atomic_object(object) || is_barrier_object(object) ||
      id2string(object).starts_with("__ESBMC_po_"))
      continue;
    std::set<size_t> accesses(write_ids.begin(), write_ids.end());
    if (auto it = reads.find(object); it != reads.end())
      accesses.insert(it->second.begin(), it->second.end());
    for (size_t w : write_ids)
      for (size_t other : accesses)
        if (
          !(is_atomic_access(object, *events[w].step) &&
            is_atomic_access(object, *events[other].step)) &&
          !same_thread(w, other) &&
          !(in_atomic.contains(w) && in_atomic.contains(other)) &&
          (w < other ||
           events[other].step->type != symex_targett::SHARED_WRITE))
          claim_no_race(w, other);
  }
}

/// A race is a pair of conflicting events with no event between them in some
/// execution: the schedule can then run either one first. An atomic section's
/// bounds access no memory, so they do not separate a plain access from one
/// inside the section (#2386).
void memory_model_sct::claim_no_race(size_t a, size_t b)
{
  const expr2tc common =
    overlap(events[a].step->original_lhs, events[b].step->original_lhs);
  if (is_false(common))
    return;
  std::vector<expr2tc> adjacent{common, or2tc(before(a, b), before(b, a))};
  // An access through a pointer touches only the object it reaches.
  for (size_t access : {a, b})
    if (
      const expr2tc &touches = events[access].step->original_rhs;
      !is_nil_expr(touches))
      adjacent.push_back(touches);
  // An undone lock orders nothing, so both accesses must have happened, in an
  // execution that reaches no cut.
  if (deadlocks)
    adjacent.insert(adjacent.end(), {done(a), done(b), uncut});
  for (size_t c = 0; c < events.size(); ++c)
    if (c != a && c != b && !is_atomic_bound(c))
      adjacent.push_back(implies2tc(
        events[c].step->guard,
        not2tc(or2tc(
          and2tc(before(a, c), before(c, b)),
          and2tc(before(b, c), before(c, a))))));

  const eventt &second = events[b];
  const bool both_write = second.step->type == symex_targett::SHARED_WRITE;
  claims.emplace_back();
  symex_target_equationt::SSA_stept &step = claims.back();
  step.type = symex_targett::ASSERT;
  step.guard = and2tc(events[a].step->guard, second.step->guard);
  // The encoding reads only cond, as for a claim symex makes.
  step.cond_neg = and2tc(step.guard, conjunction(adjacent));
  step.cond = not2tc(step.cond_neg);
  step.source = second.step->source;
  std::string comment = both_write ? "W/W" : "R/W";
  comment += " data race on ";
  comment += id2string(to_symbol2t(second.step->lhs).thename);
  step.comment = comment;
}

/// A deadlock is a prefix after which main, and every other thread that has
/// events left, waits at its first pending event. Returning from main ends
/// the process, so main must be one of the waiting threads unless it called
/// pthread_exit; then some other thread must wait.
void memory_model_sct::claim_no_deadlock()
{
  auto main_it = per_thread.find(0);
  if (main_it == per_thread.end())
    return;

  // A thread whose spawn is still pending at the stop time cannot run.
  std::map<unsigned, std::vector<expr2tc>> unspawned;
  for (size_t s : spawns)
    unspawned[thread_of(*events[s].step)].push_back(
      and2tc(events[s].step->guard, not2tc(done(s))));

  std::vector<expr2tc> all_wait;
  std::vector<expr2tc> some_waits{gen_false_expr()};
  for (const auto &[thread, ids] : per_thread)
  {
    std::vector<expr2tc> waiting{gen_false_expr()};
    for (const expr2tc &pending : unspawned[thread])
      waiting.push_back(pending);
    // Shared across the iterations, so the formula grows linearly.
    expr2tc earlier_done = gen_true_expr();
    for (size_t id : ids)
    {
      const expr2tc &guard = events[id].step->guard;
      waiting.push_back(
        conjunction({guard, not2tc(done(id)), earlier_done, waits(id)}));
      earlier_done = and2tc(earlier_done, implies2tc(guard, done(id)));
    }
    some_waits.push_back(disjunction(waiting));
    all_wait.push_back(or2tc(
      thread == 0 ? main_exited(ids) : finished(thread), disjunction(waiting)));
  }
  all_wait.push_back(disjunction(some_waits));

  claims.emplace_back();
  symex_target_equationt::SSA_stept &step = claims.back();
  step.type = symex_targett::ASSERT;
  step.guard = gen_true_expr();
  all_wait.push_back(uncut);
  step.cond_neg = conjunction(all_wait);
  step.cond = not2tc(step.cond_neg);
  step.source = events[main_it->second.back()].step->source;
  step.comment = "Deadlocked state";
}

/// Whether main, whose events are \p ids, has called pthread_exit, which
/// writes its end value and leaves the process to the other threads.
expr2tc memory_model_sct::main_exited(const std::vector<size_t> &ids) const
{
  std::vector<expr2tc> exits{gen_false_expr()};
  for (size_t id : ids)
  {
    const symex_target_equationt::SSA_stept &step = *events[id].step;
    if (
      step.type == symex_targett::SHARED_WRITE &&
      object_of(step) == "__ESBMC_po_end$0")
      exits.push_back(and2tc(step.guard, done(id)));
  }
  return disjunction(exits);
}

/// Whether \p id, pending at the stop time, cannot run: it locks a mutex
/// whose last lock in the prefix has no release after it, read-locks a rwlock
/// whose write lock has none, or joins a thread with events left. A trylock
/// that would wait returns EBUSY instead, which its BUSY event covers.
expr2tc memory_model_sct::waits(size_t id) const
{
  const symex_target_equationt::SSA_stept &step = *events[id].step;
  if (step.type == symex_targett::JOIN)
  {
    std::vector<expr2tc> unfinished{gen_false_expr()};
    for (const auto &[names, k] : joined(step))
      unfinished.push_back(and2tc(names, not2tc(finished(k))));
    return disjunction(unfinished);
  }
  if (
    (step.type != symex_targett::LOCK && step.type != symex_targett::RDLOCK) ||
    trylocks.contains(id))
    return gen_false_expr();
  return held(
    object_of(step),
    id,
    [this](size_t e) { return done(e); },
    step.type == symex_targett::RDLOCK);
}

/// Whether a lock of \p mutex, the mutex event \p query names, that
/// \p happened has no release that also \p happened after it.
expr2tc memory_model_sct::held(
  const irep_idt &mutex,
  size_t query,
  const std::function<expr2tc(size_t)> &happened,
  bool write_locks_only) const
{
  auto lock_it = locks.find(mutex);
  if (lock_it == locks.end())
    return gen_false_expr();
  auto unlock_it = unlocks.find(mutex);
  const bool rwlock = rwlocks.contains(mutex);
  // The false seeds: disjunction() of nothing is true.
  std::vector<expr2tc> held{gen_false_expr()};
  for (size_t taken : lock_it->second)
  {
    if (write_locks_only && events[taken].step->type == symex_targett::RDLOCK)
      continue;
    std::vector<expr2tc> released{gen_false_expr()};
    if (unlock_it != unlocks.end())
      for (size_t u : unlock_it->second)
        if (!rwlock || same_thread(taken, u))
          released.push_back(on_same_mutex(
            taken, u, {events[u].step->guard, happened(u), before(taken, u)}));
    held.push_back(on_same_mutex(
      taken,
      query,
      {events[taken].step->guard,
       happened(taken),
       not2tc(disjunction(released))}));
  }
  return disjunction(held);
}

/// A claim is violated by a prefix that reaches it: its thread's spawn and
/// earlier events have happened. Other threads need not finish, so a run that
/// deadlocks after the claim, or holds a mutex past a bound cut, still counts.
void memory_model_sct::reached_claims_only(
  symex_target_equationt::SSA_stepst &steps) const
{
  std::map<unsigned, expr2tc> reached;
  auto upto = [this, &reached](unsigned thread) -> expr2tc & {
    return reached.try_emplace(thread, uncut).first->second;
  };
  for (size_t s : spawns)
  {
    expr2tc &r = upto(thread_of(*events[s].step));
    r = and2tc(r, implies2tc(events[s].step->guard, done(s)));
  }

  size_t id = 0;
  for (auto &step : steps)
  {
    expr2tc &r = upto(step.source.thread_nr);
    if (step.is_event() && !step.ignore)
    {
      assert(events[id].step == &step);
      r = and2tc(r, implies2tc(step.guard, done(id++)));
    }
    else if (step.is_assert())
    {
      step.cond = implies2tc(r, step.cond);
      if (!is_nil_expr(step.cond_neg))
        step.cond_neg = and2tc(r, step.cond_neg);
    }
  }
}

/// With \p deadlocks a HALT marks a bound cut or a failed assumption, and an
/// execution that reaches one is not counted.
expr2tc memory_model_sct::cuts_not_reached() const
{
  std::vector<expr2tc> all;
  for (size_t id = 0; id < events.size(); ++id)
    if (events[id].step->type == symex_targett::HALT)
      all.push_back(implies2tc(events[id].step->guard, not2tc(done(id))));
  return conjunction(all);
}

expr2tc memory_model_sct::finished(unsigned thread) const
{
  std::vector<expr2tc> all;
  if (auto it = per_thread.find(thread); it != per_thread.end())
    for (size_t id : it->second)
      all.push_back(implies2tc(events[id].step->guard, done(id)));
  return conjunction(all);
}

expr2tc memory_model_sct::done(size_t id) const
{
  return lessthan2tc(
    events[id].clock, symbol2tc(clock_type, "__ESBMC_po_stop"));
}

void memory_model_sct::constrain(const expr2tc &cond, const eventt &about)
{
  constraints.emplace_back();
  symex_target_equationt::SSA_stept &step = constraints.back();
  step.type = symex_targett::ASSUME;
  step.guard = gen_true_expr();
  step.cond = cond;
  step.source = about.step->source;
  step.hidden = true;
}

expr2tc memory_model_sct::before(size_t a, size_t b) const
{
  return lessthan2tc(events[a].clock, events[b].clock);
}

bool memory_model_sct::is_atomic_bound(size_t id) const
{
  const symex_targett::step_typet type = events[id].step->type;
  return type == symex_targett::ATOMIC_BEGIN ||
         type == symex_targett::ATOMIC_END;
}

bool memory_model_sct::is_atomic_object(const irep_idt &object) const
{
  const symbolt *symbol = ns ? ns->lookup(object) : nullptr;
  return symbol && symbol->get_type().get_bool("#atomic");
}

/// The operational model waits on a barrier by reading its generation
/// outside an atomic section, and no user access touches its fields.
bool memory_model_sct::is_barrier_object(const irep_idt &object) const
{
  const symbolt *symbol = ns ? ns->lookup(object) : nullptr;
  if (!symbol)
    return false;
  const type2tc t = ns->follow(migrate_symbol_type(*symbol));
  return is_structure_type(t) &&
         struct_union_name(t).as_string().contains("pthread_barrier_t");
}

/// Whether \p step accesses an _Atomic object: its lvalue is _Atomic, which is
/// all that tells for heap memory, or it names an _Atomic part of \p object.
bool memory_model_sct::is_atomic_access(
  const irep_idt &object,
  const symex_target_equationt::SSA_stept &step) const
{
  if (step.atomic)
    return true;
  const symbolt *symbol = ns ? ns->lookup(object) : nullptr;
  if (!symbol)
    return false;
  typet type = symbol->get_type();
  for (const expr2tc &part : access_path(step.original_lhs))
  {
    type = ns->follow(type);
    if (
      is_member2t(part) &&
      (type.id() == typet::t_struct || type.id() == typet::t_union))
    {
      const struct_union_typet &s = to_struct_union_type(type);
      const irep_idt &name = to_member2t(part).member;
      const struct_typet::componentt *c = nullptr;
      for (const auto &comp : s.components())
        if (comp.get_name() == name)
          c = &comp;
      if (!c)
        return false;
      type = c->type();
    }
    else if (is_index2t(part) && type.is_array())
      type = type.subtype();
    else
      return false;
    if (type.get_bool("#atomic"))
      return true;
  }
  return false;
}

bool memory_model_sct::is_private(
  const std::vector<size_t> &read_ids,
  const std::vector<size_t> &write_ids) const
{
  const size_t first = read_ids.front();
  auto other = [&](size_t id) { return !same_thread(id, first); };
  if (std::any_of(read_ids.begin(), read_ids.end(), other))
    return false;
  if (std::none_of(write_ids.begin(), write_ids.end(), other))
    return true;

  // The other writes must all come before the one spawn of the reader's
  // thread, in the spawner's program order, so they precede all its events.
  const unsigned owner = events[first].step->source.thread_nr;
  std::optional<size_t> spawn;
  for (size_t s : spawns)
    if (thread_of(*events[s].step) == owner)
    {
      if (spawn)
        return false;
      spawn = s;
    }
  if (!spawn)
    return false;
  expr2tc spawned = events[*spawn].step->guard;
  simplify(spawned);
  const std::vector<size_t> &spawner =
    per_thread.at(events[*spawn].step->source.thread_nr);
  const bool halts_first =
    std::any_of(spawner.begin(), spawner.end(), [&](size_t id) {
      return id < *spawn && events[id].step->type == symex_targett::HALT;
    });
  return is_true(spawned) && !halts_first &&
         std::all_of(write_ids.begin(), write_ids.end(), [&](size_t w) {
           return !other(w) || (same_thread(w, *spawn) && w < *spawn);
         });
}

bool memory_model_sct::same_thread(size_t a, size_t b) const
{
  return events[a].step->source.thread_nr == events[b].step->source.thread_nr;
}
