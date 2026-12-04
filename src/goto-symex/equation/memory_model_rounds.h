#pragma once

#include <goto-symex/equation/memory_model_sc.h>

#include <map>
#include <vector>

/// --partial-order --rounds K (#10990, plan phase 5 item 5): only the
/// executions in which the threads take turns in thread-number order, for at
/// most K rounds. Per object and turn of a thread that writes it, one value
/// carries the object out of the turn. A read takes its thread's latest
/// earlier write in its round, else the value its turn began with, so there is
/// no reads-from choice and the value constraints grow linearly with K and the
/// events. Each event's clock follows from its round, its thread's place and
/// its position, so spawns, joins, atomic sections and locks keep the SC
/// model's constraints.
class memory_model_roundst : public memory_model_sct
{
public:
  explicit memory_model_roundst(unsigned rounds) : rounds(rounds)
  {
  }

  bool run(symex_target_equationt::SSA_stepst &steps) override;

private:
  const unsigned rounds;
  type2tc round_type;
  std::vector<expr2tc> round_of;

  size_t clock_values(size_t n_events) const override;
  void isolate(size_t begin, size_t end) override;
  void round_clocks();
  void values();
  expr2tc latest_in_round(
    const std::vector<size_t> &write_ids,
    const expr2tc &round,
    const expr2tc &otherwise) const;
};
