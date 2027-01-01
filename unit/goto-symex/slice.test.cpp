/*******************************************************************
 Module: Slicer dependency closure on the real symex_slicet

 H-A4's A4.2 obligation, discharged at Tier B (P0, I11/I12, M5) of
 docs/roadmap/goto-symex-verification-plan.md.

 The slicer is the only stage that *deletes* constraints (§2.3), so its one
 non-negotiable property is closure: a step it keeps must not read a definition
 it threw away. If it does, the retained step reads a free symbol instead of the
 value the program computed -- the solver is then answering a question about a
 different program, and the direction is unbounded.

 §7.1 specced this as a Tier-A transcription of `symex_slicet`. Per §6.4 it is
 here instead: the property is entirely observable on the equation the real
 slicer rewrites, so transcribing the algorithm would add drift risk (§9.1) and
 verify a copy. A4.1 (equisatisfiability) is a different matter, discharged
 empirically by H-C1 -- see §15 M5.

 \*******************************************************************/

#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <set>
#include <string>
#include <vector>

#include <goto-symex/equation/slice.h>

#include "ssa_validator.h"
#include "symex_run.h"

namespace
{
using symex_ssa::collect_ssa_reads;
using symex_ssa::is_ssa_symbol;

struct slice_result
{
  size_t retained;
  size_t ignored;
  /** Retained steps reading a name whose every definition was sliced away. */
  std::vector<std::string> dangling_reads;
  /** Assertions the slicer ignored -- it must never drop a claim. */
  size_t ignored_assertions;
  /** Retained reads of a retained definition: what closure is *about*. */
  size_t live_reads;
  /** Array stores neutralised in place. The slicer removes information two
   *  ways: `ignore` on the step, and rewriting an assignment's `cond` to
   *  `lhs == src` so a dead store encodes the identity. A closure check that
   *  reads only `ignore` is blind to the second -- deleting the
   *  `array_disqualified` consultation in slice.cpp leaves every `ignore` flag
   *  unchanged and so goes unnoticed. */
  size_t elided_stores;
};

/** True if the slicer rewrote this assignment's encoding away from its rhs. */
bool store_elided(const symex_target_equationt::SSA_stept &step)
{
  if (!step.is_assignment() || is_nil_expr(step.rhs) || is_nil_expr(step.cond))
    return false;
  if (!is_with2t(step.rhs))
    return false;
  return step.cond != expr2tc(equality2tc(step.lhs, step.rhs));
}

/** Run the real slicer over `eq` and audit what it left behind. */
slice_result slice_and_audit(symex_run::equation &run)
{
  symex_target_equationt &eq = run.get();

  // The equation symex hands back is unsliced: bmc.cpp runs the slicer
  // afterwards. Assert that, so this test cannot silently degrade into
  // re-slicing an already-sliced formula.
  for (const auto &step : eq.SSA_steps)
    REQUIRE_FALSE(step.ignore);

  symex_slicet slicer(run.options());
  slicer.run(eq.SSA_steps);

  std::set<std::string> retained_definitions;
  std::set<std::string> sliced_definitions;
  for (const auto &step : eq.SSA_steps)
  {
    if (!step.is_assignment() || !is_ssa_symbol(step.lhs))
      continue;
    const std::string name = to_symbol2t(step.lhs).get_symbol_name();
    (step.ignore ? sliced_definitions : retained_definitions).insert(name);
  }

  slice_result out{0, 0, {}, 0, 0, 0};
  for (const auto &step : eq.SSA_steps)
  {
    if (step.ignore)
    {
      out.ignored++;
      if (step.is_assert())
        out.ignored_assertions++;
      continue;
    }
    out.retained++;
    if (store_elided(step))
      out.elided_stores++;

    std::set<std::string> reads;
    collect_ssa_reads(step.guard, reads);
    if (step.is_assignment())
      collect_ssa_reads(step.rhs, reads);
    else
      collect_ssa_reads(step.cond, reads);

    // A name with no definition anywhere is a free symbol (nondet, argument,
    // uninitialised global) and always was; only a name whose definitions were
    // *all* sliced is a closure violation.
    for (const std::string &name : reads)
    {
      if (retained_definitions.contains(name))
        out.live_reads++;
      else if (sliced_definitions.contains(name))
        out.dangling_reads.push_back(name);
    }
  }
  return out;
}

void require_closed(const std::string &src)
{
  symex_run::equation run(src);
  const slice_result r = slice_and_audit(run);

  // Non-vacuity: closure holds trivially if the slicer removed nothing, and
  // trivially if it removed everything.
  INFO("retained " << r.retained << ", ignored " << r.ignored);
  REQUIRE(r.ignored > 0);
  REQUIRE(r.retained > 0);
  // ... and the retained steps must actually read retained definitions, or the
  // closure check below has nothing to rule on.
  REQUIRE(r.live_reads > 0);

  INFO(
    "reads of sliced-away definitions: "
    << symex_ssa::describe(r.dangling_reads));
  CHECK(r.dangling_reads.empty());
  CHECK(r.ignored_assertions == 0);
}
} // namespace

TEST_CASE("the slicer keeps every definition it still reads", "[symex][slice]")
{
  require_closed(R"(
int nondet_int(void);
int main(void)
{
  int used = nondet_int();
  int dead = nondet_int();
  int chain = used + 1;
  dead = dead * 2;
  __ESBMC_assert(chain > used, "chain");
  return 0;
}
)");
}

TEST_CASE("closure survives a branch and a join", "[symex][slice]")
{
  require_closed(R"(
int nondet_int(void);
int main(void)
{
  int x = nondet_int();
  int unused = nondet_int();
  if (nondet_int() > 0)
    x = nondet_int();
  else
    unused = nondet_int();
  __ESBMC_assert(x != 424242, "phi read");
  return 0;
}
)");
}

TEST_CASE("closure survives a call and an unwound loop", "[symex][slice]")
{
  require_closed(R"(
int nondet_int(void);
int twice(int v) { return v + v; }
int main(void)
{
  int total = 0;
  int untouched = nondet_int();
  for (int i = 0; i < 3; i++)
    total += twice(nondet_int());
  __ESBMC_assert(total != 424242, "loop read");
  return 0;
}
)");
}

TEST_CASE("closure survives constant array indices", "[symex][slice]")
{
  // scan_array_uses / index_reads: a store to one constant index may be elided
  // only if no retained read can observe it.
  // The elements are pointers, so the stores reach the slicer at all: a refused
  // numeric store is re-offered as a read of the array being assigned and the
  // array keeps propagating (#7597), but a pointer is never carried, so a
  // pointer element still ends propagation. That dependence is load-bearing --
  // if is_immutable_value ever admitted pointers, these two cases would stop
  // exercising the slicer rather than fail. One shared definition, so eliding
  // the dead stores does not strand it -- an elided store's rhs still names its
  // operands even though its encoding no longer does, and the audit reads it.
  symex_run::equation run(R"(
int *nondet_ptr(void);
int main(void)
{
  int *arr[4];
  int *p = nondet_ptr();
  arr[0] = p + 1;
  arr[1] = p + 2;
  arr[2] = p + 3;
  arr[3] = p + 4;
  __ESBMC_assert(arr[1] != 0, "read one index");
  return 0;
}
)");

  const slice_result r = slice_and_audit(run);
  INFO(
    "reads of sliced-away definitions: "
    << symex_ssa::describe(r.dangling_reads));
  CHECK(r.dangling_reads.empty());
  CHECK(r.ignored_assertions == 0);
  // Only index 1 is read, so the other three stores are dead. Requiring the
  // elision to happen keeps the symbolic-index case below honest: if the
  // optimisation stopped firing entirely, that case would pass for free.
  REQUIRE(r.elided_stores > 0);
}

TEST_CASE("a symbolic array index disqualifies the array", "[symex][slice]")
{
  // The shape H-A4's twin targets: with a symbolic index the slicer cannot know
  // which element is read, so it must retain every store to that array. Same
  // non-propagating stores as the case above, so the two differ only in the
  // index and `elided_stores == 0` cannot hold for want of a store.
  symex_run::equation run(R"(
int *nondet_ptr(void);
int nondet_int(void);
int main(void)
{
  int *arr[4];
  int *p = nondet_ptr();
  arr[0] = p + 1;
  arr[1] = p + 2;
  arr[2] = p + 3;
  arr[3] = p + 4;
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 4);
  __ESBMC_assert(arr[i] != 0, "symbolic read");
  return 0;
}
)");

  const slice_result r = slice_and_audit(run);
  INFO(
    "reads of sliced-away definitions: "
    << symex_ssa::describe(r.dangling_reads));
  CHECK(r.dangling_reads.empty());
  CHECK(r.ignored_assertions == 0);
  REQUIRE(r.live_reads > 0);
  // The read index is unknown, so no store to this array may be neutralised.
  CHECK(r.elided_stores == 0);
}

TEST_CASE(
  "dead stores are kept for a solver filled during symex",
  "[symex][slice]")
{
  // The --smt-during-symex solver holds each store as symex wrote it, so an
  // identity in its place would make the formula contradict itself (#13301).
  symex_run::equation run(R"(
int *nondet_ptr(void);
int main(void)
{
  int *arr[2];
  int *p = nondet_ptr();
  arr[0] = p + 1;
  arr[1] = p + 2;
  __ESBMC_assert(arr[1] != 0, "read one index");
  return 0;
}
)");
  auto elided_stores = [&run](bool during_symex) {
    optionst options = run.options();
    options.set_option("smt-during-symex", during_symex);
    symex_target_equationt eq = run.get();
    symex_slicet(options).run(eq.SSA_steps);
    return std::count_if(
      eq.SSA_steps.begin(), eq.SSA_steps.end(), store_elided);
  };
  CHECK(elided_stores(false) > 0);
  CHECK(elided_stores(true) == 0);
}

TEST_CASE(
  "a claim sliced in place matches the claim sliced in a copy",
  "[symex][slice]")
{
  // --multi-property slices each claim over a view of the shared equation and
  // keeps only the steps it needs; every step must come out as slicing a copy
  // of the whole equation leaves it.
  symex_run::equation run(R"(
int *nondet_ptr(void);
int nondet_int(void);
int main(void)
{
  int *arr[4];
  int *p = nondet_ptr();
  int unused = nondet_int();
  arr[0] = p + 1;
  arr[1] = p + 2;
  arr[2] = p + 3;
  arr[3] = p + 4;
  __ESBMC_assert(arr[1] != 0, "read one index");
  if (nondet_int() > 0)
    unused = unused + 1;
  __ESBMC_assert(unused != 424242, "second claim");
  return 0;
}
)");
  const symex_target_equationt &eq = run.get();
  contextt context;
  namespacet ns(context);

  size_t cut = 0;
  size_t elided = 0;
  for (size_t claim = 1; claim <= 2; ++claim)
  {
    symex_target_equationt copy = eq;
    claim_slicer(claim, false, false, ns).run(copy.SSA_steps);
    symex_slicet(run.options()).run(copy.SSA_steps);

    std::vector<symex_target_equationt::sliced_stept> view;
    for (const auto &step : eq.SSA_steps)
      view.emplace_back(step);
    claim_slicer(claim, false, false, ns).run(view);
    symex_slicet(run.options()).run(view);
    const symex_target_equationt sliced(eq, view);

    auto expected = copy.SSA_steps.begin();
    sliced.for_each_step(
      [&](const symex_target_equationt::SSA_stept &step) {
        REQUIRE(expected != copy.SSA_steps.end());
        CHECK(step.ignore == expected->ignore);
        CHECK(step.cond == expected->cond);
        CHECK(step.original_rhs == expected->original_rhs);
        CHECK(step.hidden == expected->hidden);
        elided += store_elided(step);
        ++expected;
      },
      [&](const symex_target_equationt::SSA_stept &step) {
        REQUIRE(expected != copy.SSA_steps.end());
        CHECK(expected->ignore);
        CHECK(step.lhs == expected->lhs);
        ++cut;
        ++expected;
      });
    CHECK(expected == copy.SSA_steps.end());
  }
  // Non-vacuity: steps were cut, and a held step carries a rewritten store.
  CHECK(cut > 0);
  CHECK(elided > 0);
}

TEST_CASE("an event guard keeps the array stores it reads", "[symex][slice]")
{
  // --partial-order guards a join on a symbolic thread id with a read of the
  // ids' array, and that read is in no assignment or claim.
  const type2tc ids_type = array_type2tc(get_int32_type(), gen_ulong(2), false);
  auto ids = [&](unsigned version) {
    return symbol2tc(
      ids_type, "ids", symbol2t::renaming_level::level2_global, 0, version);
  };
  auto elem = [](unsigned i) {
    return constant_int2tc(get_uint64_type(), BigInt(i));
  };
  const expr2tc one = constant_int2tc(get_int32_type(), BigInt(1));

  for (unsigned read : {0u, 1u})
  {
    contextt context;
    const namespacet ns(context);
    symex_target_equationt eq(ns);
    symex_targett::sourcet source;
    const expr2tc store = with2tc(ids_type, ids(1), elem(0), one);
    eq.assignment(
      gen_true_expr(),
      ids(2),
      ids(2),
      store,
      store,
      source,
      {},
      false,
      0,
      expr2tc());
    eq.event(
      equality2tc(index2tc(get_int32_type(), ids(2), elem(read)), one),
      symex_targett::JOIN,
      constant_int2tc(get_uint32_type(), BigInt(1)),
      source);

    optionst options;
    symex_slicet(options).run(eq.SSA_steps);

    const auto &assign = eq.SSA_steps.front();
    REQUIRE_FALSE(assign.ignore);
    INFO("the join reads element " << read);
    CHECK(store_elided(assign) == (read != 0));
  }
}
