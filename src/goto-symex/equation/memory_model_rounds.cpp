#include <goto-symex/equation/memory_model_rounds.h>
#include <irep2/irep2_utils.h>
#include <util/message/message.h>

#include <algorithm>
#include <bit>
#include <map>
#include <string>

bool memory_model_roundst::run(symex_target_equationt::SSA_stepst &steps)
{
  if (infer)
  {
    rounds = needed_rounds(steps);
    log_status("--infer-rounds: {} rounds", rounds);
  }
  start(steps);
  round_clocks();
  values();
  thread_order();
  atomic_sections();
  mutexes();
  checked_unlocks();
  steps.splice(steps.begin(), constraints);
  return true;
}

namespace
{
bool is_lock(symex_targett::step_typet type)
{
  return type == symex_targett::LOCK || type == symex_targett::RDLOCK ||
         type == symex_targett::UNLOCK || type == symex_targett::BUSY ||
         type == symex_targett::RDBUSY;
}

/// The latest thread that reads, writes, or locks or unlocks each object.
class latest_accesst
{
public:
  void record(const symex_target_equationt::SSA_stept &step, irep_idt object)
  {
    const unsigned t = step.source.thread_nr;
    last = std::max(last, t);
    if (step.type == symex_targett::SHARED_READ)
      raise(reader, object, t);
    else if (step.type == symex_targett::SHARED_WRITE)
    {
      raise(writer, object, t);
      if (!is_nil_expr(step.rhs))
        raise(reader, object, t);
    }
    else if (is_lock(step.type))
      raise(locker, object, t);
  }

  /// Whether \p step may follow an event of a later thread: it conflicts
  /// with a later thread's access, lock or unlock of \p object, or joins a
  /// later thread.
  bool follows_later(
    const symex_target_equationt::SSA_stept &step,
    irep_idt object,
    unsigned joined) const
  {
    const unsigned t = step.source.thread_nr;
    auto after = [&object, t](const std::map<irep_idt, unsigned> &m) {
      auto it = m.find(object);
      return it != m.end() && it->second > t;
    };
    switch (step.type)
    {
    case symex_targett::SHARED_READ:
      return after(writer);
    case symex_targett::SHARED_WRITE:
      return after(writer) || after(reader);
    case symex_targett::JOIN:
      return is_constant_int2t(step.lhs) ? joined > t : t != last;
    default:
      return is_lock(step.type) && after(locker);
    }
  }

private:
  std::map<irep_idt, unsigned> reader, writer, locker;
  unsigned last = 0;

  static void raise(std::map<irep_idt, unsigned> &m, irep_idt o, unsigned t)
  {
    unsigned &latest = m.try_emplace(o, t).first->second;
    latest = std::max(latest, t);
  }
};
} // namespace

/// An execution needs a later round only where an event must follow an
/// event of a later thread in the turn order; symex appends a spawned thread
/// after its spawner. An execution passes each event once, so one round plus
/// one per such event is enough for all of them.
unsigned memory_model_roundst::needed_rounds(
  const symex_target_equationt::SSA_stepst &steps)
{
  auto object = [](const symex_target_equationt::SSA_stept &step) {
    const bool access = step.type == symex_targett::SHARED_READ ||
                        step.type == symex_targett::SHARED_WRITE;
    return access || is_lock(step.type) ? object_of(step) : irep_idt();
  };
  latest_accesst latest;
  for (const auto &step : steps)
    if (step.is_event() && !step.ignore)
      latest.record(step, object(step));

  unsigned needed = 1;
  for (const auto &step : steps)
  {
    if (!step.is_event() || step.ignore)
      continue;
    const bool known =
      step.type == symex_targett::JOIN && is_constant_int2t(step.lhs);
    needed +=
      latest.follows_later(step, object(step), known ? thread_of(step) : 0);
  }
  return needed;
}

size_t memory_model_roundst::clock_values(size_t n_events) const
{
  return rounds * std::max<size_t>(1, threads.size()) * n_events;
}

/// An event's clock is ((round * threads) + place) * events + id, and the
/// rounds of a thread's events never decrease.
void memory_model_roundst::round_clocks()
{
  round_type = get_uint_type(std::max<unsigned>(1, std::bit_width(rounds - 1)));
  const expr2tc bound = constant_int2tc(round_type, BigInt(rounds));
  const expr2tc n_threads = constant_int2tc(clock_type, BigInt(threads.size()));
  const expr2tc n_events = constant_int2tc(clock_type, BigInt(events.size()));

  round_of.assign(events.size(), expr2tc());
  size_t place = 0;
  for (unsigned thread : threads)
  {
    const expr2tc here = constant_int2tc(clock_type, BigInt(place++));
    const std::vector<size_t> &ids = per_thread[thread];
    for (size_t k = 0; k < ids.size(); ++k)
    {
      const size_t id = ids[k];
      const eventt &event = events[id];
      round_of[id] =
        symbol2tc(round_type, "__ESBMC_po_round$" + std::to_string(id));
      if (BigInt(rounds) < BigInt::power2(round_type->get_width()))
        constrain(lessthan2tc(round_of[id], bound), event);
      if (k > 0)
        constrain(lessthanequal2tc(round_of[ids[k - 1]], round_of[id]), event);
      const expr2tc turn = add2tc(
        clock_type,
        mul2tc(clock_type, typecast2tc(clock_type, round_of[id]), n_threads),
        here);
      constrain(
        equality2tc(
          event.clock,
          add2tc(
            clock_type,
            mul2tc(clock_type, turn, n_events),
            constant_int2tc(clock_type, BigInt(id)))),
        event);
    }
  }
}

/// The value of the latest write in \p write_ids that happens in \p round, or
/// \p otherwise if none does.
expr2tc memory_model_roundst::latest_in_round(
  const std::vector<size_t> &write_ids,
  const expr2tc &round,
  const expr2tc &otherwise) const
{
  expr2tc value = otherwise;
  for (size_t w : write_ids)
  {
    const symex_target_equationt::SSA_stept &write = *events[w].step;
    value = if2tc(
      value->type,
      and2tc(write.guard, equality2tc(round_of[w], round)),
      write.lhs,
      value);
  }
  return value;
}

void memory_model_roundst::values()
{
  for (const auto &[object, write_ids] : writes)
  {
    std::map<unsigned, std::vector<size_t>> by_thread;
    for (size_t w : write_ids)
      by_thread[events[w].step->source.thread_nr].push_back(w);

    const type2tc &type = events[write_ids.front()].step->lhs->type;
    const std::string name = "__ESBMC_po_round_value$" + id2string(object);
    // start[r][t]: the object's value when thread t's turn in round r begins.
    std::vector<std::map<unsigned, expr2tc>> start(rounds);
    expr2tc carried = symbol2tc(type, name + "$init");
    for (unsigned r = 0; r < rounds; ++r)
      for (unsigned thread : threads)
      {
        start[r][thread] = carried;
        auto it = by_thread.find(thread);
        if (it == by_thread.end())
          continue;
        const expr2tc out = symbol2tc(
          type, name + "$" + std::to_string(r) + "$" + std::to_string(thread));
        const expr2tc round = constant_int2tc(round_type, BigInt(r));
        constrain(
          same_value(out, latest_in_round(it->second, round, carried)),
          events[it->second.front()]);
        carried = out;
      }

    auto it = reads.find(object);
    if (it == reads.end())
      continue;
    for (size_t r : it->second)
    {
      const eventt &read = events[r];
      const unsigned thread = read.step->source.thread_nr;
      expr2tc began = start[rounds - 1][thread];
      for (unsigned k = rounds - 1; k-- > 0;)
        began = if2tc(
          type,
          equality2tc(round_of[r], constant_int2tc(round_type, BigInt(k))),
          start[k][thread],
          began);

      std::vector<size_t> own;
      for (size_t w : by_thread[thread])
        if (w < r)
          own.push_back(w);
      constrain(
        implies2tc(
          read.step->guard,
          same_value(
            value_read(*read.step), latest_in_round(own, round_of[r], began))),
        read);
    }
  }
}

/// A section that begins and ends in one round runs within one turn.
void memory_model_roundst::isolate(size_t begin, size_t end)
{
  constrain(
    implies2tc(
      events[begin].step->guard, equality2tc(round_of[begin], round_of[end])),
    events[begin]);
}
