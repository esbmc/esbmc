/*******************************************************************
 Module: --partial-order --rounds memory model (#10990)

 Hand-built two-thread equations. Each test fixes the rounds and the clocks
 they imply, derives the turn values from their defining constraints, and
 checks whether every constraint memory_model_roundst prepends holds.

 \*******************************************************************/

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <map>
#include <string>
#include <vector>

#include <goto-symex/equation/memory_model_rounds.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_utils.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

namespace
{
using valuation = std::map<expr2tc, expr2tc>;

expr2tc x(unsigned version)
{
  return symbol2tc(
    get_int32_type(),
    "c:@x",
    symbol2t::renaming_level::level2_global,
    0,
    version);
}

expr2tc num(int v)
{
  return constant_int2tc(get_int32_type(), BigInt(v));
}

void add_event(
  symex_target_equationt &eq,
  unsigned thread,
  symex_targett::step_typet type,
  const expr2tc &sym)
{
  symex_targett::sourcet source;
  source.thread_nr = thread;
  eq.event(gen_true_expr(), type, sym, source, expr2tc(), expr2tc());
}

/// Clocks and rounds are unsigned symbols the model sizes itself; a
/// valuation gives them by name.
using timest = std::map<std::string, BigInt>;

void substitute(expr2tc &e, const valuation &v, const timest &t)
{
  if (auto it = v.find(e); it != v.end())
  {
    e = it->second;
    return;
  }
  if (is_symbol2t(e) && is_unsignedbv_type(e))
    if (auto it = t.find(id2string(to_symbol2t(e).thename)); it != t.end())
    {
      REQUIRE(it->second < BigInt::power2(e->type->get_width()));
      e = constant_int2tc(e->type, it->second);
      return;
    }
  e->Foreach_operand([&](expr2tc &op) { substitute(op, v, t); });
}

/// Whether every constraint holds. A turn value takes the value its defining
/// equality gives it, and x is 0 before any write.
bool all_hold(const symex_target_equationt &eq, valuation v, const timest &t)
{
  v.emplace(
    symbol2tc(get_int32_type(), "__ESBMC_po_round_value$c:@x$init"), num(0));
  for (const auto &step : eq.SSA_steps)
  {
    if (!step.is_assume())
      continue;
    const expr2tc &cond = step.cond;
    if (
      is_equality2t(cond) && is_symbol2t(to_equality2t(cond).side_1) &&
      id2string(to_symbol2t(to_equality2t(cond).side_1).thename)
        .starts_with("__ESBMC_po_round_value$"))
    {
      expr2tc value = to_equality2t(cond).side_2;
      substitute(value, v, t);
      simplify(value);
      REQUIRE(is_constant_int2t(value));
      v[to_equality2t(cond).side_1] = value;
      continue;
    }
    expr2tc c = cond;
    substitute(c, v, t);
    simplify(c);
    REQUIRE(is_constant_bool2t(c));
    if (is_false(c))
      return false;
  }
  return true;
}

/// Two threads and a clock per event of ((round * 2) + thread) * events + id.
timest at(const std::vector<std::pair<unsigned, unsigned>> &round_thread)
{
  timest t;
  const unsigned n = round_thread.size();
  for (unsigned id = 0; id < n; ++id)
  {
    const auto [round, thread] = round_thread[id];
    t["__ESBMC_po_round$" + std::to_string(id)] = round;
    t["__ESBMC_po_clock$" + std::to_string(id)] =
      (((round * 2) + thread) * n) + id;
  }
  return t;
}

/// Events 0: W x#1, 1: R x#3 (thread 0), 2: W x#2 (thread 1).
struct write_read_writet
{
  contextt ctx;
  namespacet ns{ctx};
  symex_target_equationt eq{ns};

  explicit write_read_writet(unsigned rounds)
  {
    add_event(eq, 0, symex_targett::SHARED_WRITE, x(1));
    add_event(eq, 0, symex_targett::SHARED_READ, x(3));
    add_event(eq, 1, symex_targett::SHARED_WRITE, x(2));
    memory_model_roundst(rounds).run(eq.SSA_steps);
  }

  bool holds(int read, const timest &t) const
  {
    return all_hold(eq, {{x(1), num(1)}, {x(2), num(2)}, {x(3), num(read)}}, t);
  }
};
} // namespace

TEST_CASE("a read in its thread's write's turn sees that write", "[rounds]")
{
  write_read_writet f(2);
  const timest one_turn = at({{0, 0}, {0, 0}, {0, 1}});
  CHECK(f.holds(1, one_turn));
  CHECK_FALSE(f.holds(2, one_turn));
}

TEST_CASE("a read in a later round sees the other thread's turn", "[rounds]")
{
  write_read_writet f(2);
  const timest two_turns = at({{0, 0}, {1, 0}, {0, 1}});
  CHECK(f.holds(2, two_turns));
  CHECK_FALSE(f.holds(1, two_turns));
}

TEST_CASE("a write in a later turn is not seen earlier", "[rounds]")
{
  write_read_writet f(2);
  const timest late = at({{0, 0}, {0, 0}, {1, 1}});
  CHECK(f.holds(1, late));
  CHECK_FALSE(f.holds(2, late));
}

TEST_CASE("a thread's rounds never decrease", "[rounds]")
{
  write_read_writet f(2);
  CHECK_FALSE(f.holds(1, at({{1, 0}, {0, 0}, {0, 1}})));
}

TEST_CASE("a clock follows from its event's round", "[rounds]")
{
  write_read_writet f(2);
  timest t = at({{0, 0}, {0, 0}, {0, 1}});
  t["__ESBMC_po_clock$2"] += 1;
  CHECK_FALSE(f.holds(1, t));
}

TEST_CASE("no event runs past the last round", "[rounds]")
{
  write_read_writet f(1);
  CHECK(f.holds(1, at({{0, 0}, {0, 0}, {0, 1}})));
  CHECK_FALSE(f.holds(1, at({{0, 0}, {0, 0}, {1, 1}})));
}

TEST_CASE("an atomic section stays within one turn", "[rounds]")
{
  contextt ctx;
  namespacet ns{ctx};
  symex_target_equationt eq{ns};
  add_event(eq, 0, symex_targett::ATOMIC_BEGIN, expr2tc());
  add_event(eq, 0, symex_targett::SHARED_WRITE, x(1));
  add_event(eq, 0, symex_targett::ATOMIC_END, expr2tc());
  add_event(eq, 1, symex_targett::SHARED_WRITE, x(2));
  memory_model_roundst(2).run(eq.SSA_steps);

  const valuation v{{x(1), num(1)}, {x(2), num(2)}};
  CHECK(all_hold(eq, v, at({{0, 0}, {0, 0}, {0, 0}, {0, 1}})));
  CHECK_FALSE(all_hold(eq, v, at({{0, 0}, {1, 0}, {1, 0}, {0, 1}})));
}

namespace
{
struct inferencet
{
  contextt ctx;
  namespacet ns{ctx};
  symex_target_equationt eq{ns};

  void add(unsigned thread, symex_targett::step_typet type, const expr2tc &sym)
  {
    add_event(eq, thread, type, sym);
  }

  unsigned rounds() const
  {
    return memory_model_roundst::needed_rounds(eq.SSA_steps);
  }
};

const expr2tc m = symbol2tc(get_int32_type(), "c:@m");
} // namespace

TEST_CASE(
  "each access a later thread's write may precede adds a round",
  "[rounds]")
{
  inferencet f;
  f.add(0, symex_targett::SHARED_WRITE, x(1));
  f.add(0, symex_targett::SHARED_READ, x(3));
  f.add(1, symex_targett::SHARED_WRITE, x(2));
  CHECK(f.rounds() == 3);
}

TEST_CASE("a write a later thread reads adds a round", "[rounds]")
{
  inferencet f;
  f.add(0, symex_targett::SHARED_WRITE, x(1));
  f.add(1, symex_targett::SHARED_READ, x(2));
  CHECK(f.rounds() == 2);
}

TEST_CASE("reads and the last thread's accesses add no round", "[rounds]")
{
  inferencet f;
  f.add(0, symex_targett::SHARED_READ, x(1));
  f.add(1, symex_targett::SHARED_READ, x(2));
  f.add(1, symex_targett::SHARED_WRITE, x(3));
  f.add(1, symex_targett::JOIN, constant_int2tc(get_uint32_type(), BigInt(0)));
  CHECK(f.rounds() == 2);
}

TEST_CASE("a join on a later thread adds a round", "[rounds]")
{
  inferencet f;
  f.add(0, symex_targett::SPAWN, constant_int2tc(get_uint32_type(), BigInt(1)));
  f.add(0, symex_targett::JOIN, constant_int2tc(get_uint32_type(), BigInt(1)));
  f.add(1, symex_targett::ATOMIC_BEGIN, expr2tc());
  CHECK(f.rounds() == 2);
}

TEST_CASE(
  "a join on an unknown thread adds a round unless it is last",
  "[rounds]")
{
  const expr2tc tid = symbol2tc(get_uint32_type(), "c:@tid");
  inferencet f;
  f.add(0, symex_targett::JOIN, tid);
  f.add(1, symex_targett::JOIN, tid);
  CHECK(f.rounds() == 2);
}

TEST_CASE("a lock a later thread also takes adds a round", "[rounds]")
{
  inferencet f;
  f.add(0, symex_targett::LOCK, m);
  f.add(0, symex_targett::UNLOCK, m);
  f.add(1, symex_targett::LOCK, m);
  CHECK(f.rounds() == 3);
}

TEST_CASE(
  "inferred rounds admit an interleaving a fixed bound cuts",
  "[rounds]")
{
  contextt ctx;
  namespacet ns{ctx};
  symex_target_equationt eq{ns};
  add_event(eq, 0, symex_targett::SHARED_WRITE, x(1));
  add_event(eq, 0, symex_targett::SHARED_READ, x(3));
  add_event(eq, 1, symex_targett::SHARED_WRITE, x(2));
  memory_model_roundst().run(eq.SSA_steps);

  const valuation v{{x(1), num(1)}, {x(2), num(2)}, {x(3), num(2)}};
  CHECK(all_hold(eq, v, at({{0, 0}, {1, 0}, {0, 1}})));
}
