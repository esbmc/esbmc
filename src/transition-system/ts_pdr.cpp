#include <transition-system/ts_pdr.h>

#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/base/time_stopping.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>

#include <algorithm>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace
{
/// Literal-dropping attempts per generalisation, after the unsat core, and
/// the largest cube worth trying them on.
const unsigned drop_budget = 16;
const size_t drop_max_cube = 128;
/// CTIs one frame may find before the oracle is consulted.
const unsigned stuck_after = 8;

/// Bit b of v in two's complement: to_uint64 would drop a negative sign.
bool value_bit(const BigInt &v, unsigned width, unsigned b)
{
  return integer2binary(v, width)[width - 1 - b] == '1';
}
} // namespace

ts_pdrt::ts_pdrt(
  const transition_systemt &ts,
  const namespacet &ns,
  optionst &options)
  : ts_enginet(ts, ns, options, true, true), options_(&options)
{
  add_step(0);
  act_trans = symbol2tc(get_bool_type(), "ts$act$trans");
  ts_step_renamert at(ts, 0);
  std::vector<expr2tc> violated;
  violated.reserve(ts.bad.size());
  for (const auto &p : ts.bad)
    violated.push_back(at(p.violated));
  bad_expr = violated.empty() ? gen_false_expr() : disjunction(violated);
  trans_expr = step_constraint(0);
  solver->assert_expr(implies2tc(act_trans, trans_expr));
}

namespace
{
void collect_shared(
  const expr2tc &e,
  const transition_systemt &ts,
  std::map<std::string, expr2tc> &out,
  std::unordered_set<const expr2t *> &seen)
{
  if (is_nil_expr(e) || !seen.insert(e.get()).second)
    return;
  if (is_symbol2t(e))
  {
    if (!ts.get_step_local().contains(e))
      out.emplace(to_symbol2t(e).get_symbol_name(), e);
    return;
  }
  e->foreach_operand(
    [&](const expr2tc &op) { collect_shared(op, ts, out, seen); });
}

/// Values fixed before the loop that the step reads, by name.
std::map<std::string, expr2tc> shared_values(const transition_systemt &ts)
{
  std::map<std::string, expr2tc> shared;
  std::unordered_set<const expr2t *> seen;
  for (const auto *es : {&ts.body_defs, &ts.body_assumes, &ts.invariants})
    for (const expr2tc &e : *es)
      collect_shared(e, ts, shared, seen);
  for (const auto &p : ts.bad)
    collect_shared(p.violated, ts, shared, seen);
  for (const auto &s : ts.states)
    collect_shared(s.post, ts, shared, seen);
  collect_shared(ts.back_guard, ts, shared, seen);
  return shared;
}

/// Bit b of a constant initial value, or -1 if `init` is not a constant.
int init_bit_value(const expr2tc &init, unsigned width, unsigned b)
{
  if (!is_nil_expr(init) && is_constant_bool2t(init))
    return to_constant_bool2t(init).value ? 1 : 0;
  if (!is_nil_expr(init) && is_constant_int2t(init))
    return value_bit(to_constant_int2t(init).value, width, b) ? 1 : 0;
  return -1;
}
} // namespace

bool ts_pdrt::build_bits()
{
  if (options_->get_bool_option("int-encoding"))
  {
    reason = "PDR needs bit-vector encoding";
    return false;
  }
  // State components: the loop's live state, then every value fixed before
  // the loop that the step reads. The latter never change, but a cube that
  // omitted them would let each query choose them afresh.
  std::vector<std::pair<expr2tc, expr2tc>> components;
  std::vector<std::string> names;
  for (unsigned k = 0; k < ts.states.size(); k++)
  {
    components.emplace_back(
      ts.at_step(ts.states[k].pre, 0), ts.at_step(ts.states[k].post, 0));
    names.push_back(ts.states[k].name);
  }
  for (const auto &[name, sym] : shared_values(ts))
  {
    components.emplace_back(sym, sym);
    names.push_back(name);
  }
  for (unsigned k = 0; k < components.size(); k++)
  {
    std::string c_name = k < ts.states.size() ? names[k] : "";
    if (k >= ts.states.size())
      if (
        const symbolt *s = ns.lookup(to_symbol2t(components[k].first).thename))
        c_name = id2string(s->name);
    if (!c_name.empty())
      scope.emplace(c_name, components[k].first);
  }

  const type2tc bit_type = get_uint_type(1);
  const expr2tc one = from_integer(1, bit_type);
  // Cube literals are assumed on every query. Bitwuzla preprocesses any
  // assumption that is not a plain Boolean symbol, so name each bit once.
  auto as_symbol = [&](const expr2tc &e, const char *side) {
    if (is_symbol2t(e))
      return e;
    expr2tc s = symbol2tc(
      get_bool_type(),
      "ts$pdr$bit$" + std::to_string(cur_bit.size()) + "$" + side);
    solver->assert_expr(equality2tc(s, e));
    return s;
  };
  auto add_bit = [&](const expr2tc &c, const expr2tc &n, bool shared) {
    expr2tc cs = as_symbol(c, "cur");
    next_bit.push_back(shared ? cs : as_symbol(n, "next"));
    cur_bit.push_back(cs);
  };
  for (unsigned k = 0; k < components.size(); k++)
  {
    const auto &[cur, next] = components[k];
    component_cur.push_back(cur);
    component_next.push_back(next);
    const type2tc &t = cur->type;
    expr2tc init = k < ts.states.size() ? ts.states[k].init : expr2tc();
    const bool shared = cur == next;
    if (is_bool_type(t))
    {
      bit_of.emplace_back(k, 0);
      add_bit(cur, next, shared);
      init_bit.push_back(init_bit_value(init, 1, 0));
    }
    else if (is_bv_type(t) && t->get_width() <= 64)
      for (unsigned b = 0; b < t->get_width(); b++)
      {
        bit_of.emplace_back(k, b);
        add_bit(
          equality2tc(extract2tc(bit_type, cur, b, b), one),
          equality2tc(extract2tc(bit_type, next, b, b), one),
          shared);
        init_bit.push_back(init_bit_value(init, t->get_width(), b));
      }
    else
    {
      reason = "state component " + names[k] +
               " is not a bit-vector of at most 64 bits";
      return false;
    }
  }
  return true;
}

expr2tc ts_pdrt::literal(const litt &l, bool next) const
{
  const expr2tc &e = next ? next_bit[l.bit] : cur_bit[l.bit];
  return l.value ? e : not2tc(e);
}

expr2tc ts_pdrt::cube_expr(const cubet &c, bool next) const
{
  std::vector<expr2tc> lits;
  for (const litt &l : c)
    lits.push_back(literal(l, next));
  return conjunction(lits);
}

std::vector<expr2tc> ts_pdrt::frame(unsigned level) const
{
  std::vector<expr2tc> lits{act_inv};
  if (level == 0)
    lits.push_back(act_init);
  else
    for (unsigned j = level; j < level_lits.size(); j++)
      lits.push_back(level_lits[j]);
  lits.insert(lits.end(), lemma_lits.begin(), lemma_lits.end());
  return lits;
}

smt_resultt
ts_pdrt::solve(const std::vector<expr2tc> &assumptions, const std::string &kind)
{
  queries++;
  fine_timet start = current_time();
  smt_resultt res = solver->dec_solve_assuming(assumptions);
  auto &[count, seconds] = query_stats[kind];
  count++;
  seconds += (current_time() - start) / 1000.0;
  if (res != smt_resultt::P_SATISFIABLE && res != smt_resultt::P_UNSATISFIABLE)
    throw std::runtime_error("solver error");
  return res;
}

ts_pdrt::cubet ts_pdrt::model_cube()
{
  std::vector<BigInt> values;
  for (const expr2tc &component : component_cur)
  {
    expr2tc v = solver->get(component);
    if (is_nil_expr(v))
      throw std::runtime_error("state value missing from the model");
    if (is_constant_bool2t(v))
      values.emplace_back(to_constant_bool2t(v).value ? 1 : 0);
    else if (is_constant_int2t(v))
      values.push_back(to_constant_int2t(v).value);
    else
      throw std::runtime_error("state value missing from the model");
  }
  cubet c;
  for (unsigned i = 0; i < bit_of.size(); i++)
  {
    const auto [k, b] = bit_of[i];
    const type2tc &t = component_cur[k]->type;
    c.push_back(
      {i, value_bit(values[k], is_bool_type(t) ? 1 : t->get_width(), b)});
  }
  return c;
}

ts_pdrt::cubet ts_pdrt::lift(const cubet &s, const expr2tc &target)
{
  std::vector<expr2tc> inputs;
  for (const auto &input : ts.inputs)
  {
    expr2tc sym = ts.at_step(input.first, 0);
    expr2tc value = solver->get(sym);
    if (!is_nil_expr(value) && is_constant_expr(value))
      inputs.push_back(equality2tc(sym, value));
  }
  cubet core;
  if (
    solve_with_cube(
      {conjunction(inputs), not2tc(target)}, s, false, "lift", core) ==
    smt_resultt::P_SATISFIABLE)
    return s;
  return core;
}

smt_resultt ts_pdrt::solve_with_cube(
  std::vector<expr2tc> assumptions,
  const cubet &c,
  bool next,
  const std::string &kind,
  cubet &core)
{
  std::unordered_map<expr2tc, unsigned, irep2_hash> index;
  for (unsigned i = 0; i < c.size(); i++)
  {
    expr2tc lit = literal(c[i], next);
    index.emplace(lit, i);
    assumptions.push_back(lit);
  }
  smt_resultt res = solve(assumptions, kind);
  if (res == smt_resultt::P_SATISFIABLE)
    return res;
  core.clear();
  for (const expr2tc &u : solver->unsat_assumptions())
  {
    auto it = index.find(u);
    if (it != index.end())
      core.push_back(c[it->second]);
  }
  std::sort(core.begin(), core.end());
  // Two bits can share one literal, e.g. booleans with the same next value.
  core.erase(std::unique(core.begin(), core.end()), core.end());
  return res;
}

bool ts_pdrt::intersects_init(const cubet &c)
{
  bool symbolic = false;
  for (const litt &l : c)
  {
    if (init_bit[l.bit] < 0)
      symbolic = true;
    else if (init_bit[l.bit] != (l.value ? 1 : 0))
      return false;
  }
  if (!symbolic)
    return true;
  return solve({act_init, act_inv, cube_expr(c, false)}, "init") ==
         smt_resultt::P_SATISFIABLE;
}

bool ts_pdrt::subsumed(const cubet &c, unsigned level) const
{
  for (unsigned j = level; j < frames.size(); j++)
    for (const cubet &d : frames[j])
      if (std::includes(c.begin(), c.end(), d.begin(), d.end()))
        return true;
  return false;
}

void ts_pdrt::add_blocked(const cubet &c, unsigned level)
{
  frames[level].push_back(c);
  solver->assert_expr(
    implies2tc(level_lits[level], not2tc(cube_expr(c, false))));
}

bool ts_pdrt::relative_inductive(const cubet &c, unsigned level, cubet &core)
{
  std::vector<expr2tc> assumptions = frame(level - 1);
  assumptions.push_back(act_trans);
  assumptions.push_back(not2tc(cube_expr(c, false)));
  return solve_with_cube(assumptions, c, true, "relative-induction", core) ==
         smt_resultt::P_UNSATISFIABLE;
}

ts_pdrt::cubet
ts_pdrt::generalize(const cubet &c, unsigned level, const cubet &core)
{
  // A smaller cube still blocks at this level: its complement is contained
  // in !c, so F & !g & T & g' is implied UNSAT by the query that gave the core.
  cubet g = core;
  for (const litt &l : c)
  {
    if (!intersects_init(g))
      break;
    if (!std::binary_search(g.begin(), g.end(), l))
    {
      g.push_back(l);
      std::sort(g.begin(), g.end());
    }
  }

  unsigned attempts = 0;
  for (size_t i = 0;
       g.size() <= drop_max_cube && i < g.size() && attempts < drop_budget;)
  {
    cubet candidate = g;
    candidate.erase(candidate.begin() + i);
    if (candidate.empty() || intersects_init(candidate))
    {
      i++;
      continue;
    }
    attempts++;
    cubet smaller;
    if (relative_inductive(candidate, level, smaller))
      g = !smaller.empty() && !intersects_init(smaller) ? smaller : candidate;
    else
      i++;
  }
  return g;
}

bool ts_pdrt::block(obligationt bad, unsigned &cex_depth)
{
  std::multimap<unsigned, obligationt> queue;
  queue.emplace(bad.level, bad);
  while (!queue.empty())
  {
    obligationt ob = queue.begin()->second;
    queue.erase(queue.begin());

    if (ob.level == 0 || intersects_init(ob.cube))
    {
      cex_depth = ob.steps_to_bad;
      return false;
    }
    if (subsumed(ob.cube, ob.level))
      continue;

    cubet core;
    if (relative_inductive(ob.cube, ob.level, core))
    {
      cubet g = generalize(ob.cube, ob.level, core);
      unsigned level = ob.level;
      cubet ignored;
      while (level + 1 < frames.size() &&
             relative_inductive(g, level + 1, ignored))
        level++;
      add_blocked(g, level);
      if (level + 1 < frames.size())
        queue.emplace(
          level + 1, obligationt{level + 1, ob.cube, ob.steps_to_bad});
    }
    else
    {
      cubet pred =
        lift(model_cube(), and2tc(trans_expr, cube_expr(ob.cube, true)));
      queue.emplace(
        ob.level - 1, obligationt{ob.level - 1, pred, ob.steps_to_bad + 1});
      queue.emplace(ob.level, ob);
    }
  }
  return true;
}

unsigned ts_pdrt::propagate()
{
  for (unsigned i = 1; i + 1 < frames.size(); i++)
  {
    std::vector<cubet> stay;
    std::vector<cubet> current = frames[i];
    for (const cubet &c : current)
    {
      std::vector<expr2tc> assumptions = frame(i);
      assumptions.push_back(act_trans);
      for (const litt &l : c)
        assumptions.push_back(literal(l, true));
      if (solve(assumptions, "propagate") == smt_resultt::P_UNSATISFIABLE)
        add_blocked(c, i + 1);
      else
        stay.push_back(c);
    }
    frames[i] = stay;
    if (stay.empty())
      return i;
  }
  return 0;
}

bool ts_pdrt::check_invariant(unsigned from_level)
{
  std::vector<cubet> cubes;
  for (unsigned j = from_level; j < frames.size(); j++)
    cubes.insert(cubes.end(), frames[j].begin(), frames[j].end());

  // A second solver, so the check does not rely on how frames were encoded.
  ts_pdrt fresh(ts, ns, *options_);
  // run() has already shown the prefix cannot fail.
  if (!fresh.build_bits())
    return false;
  fresh.assume_prefix();
  std::vector<expr2tc> cur;
  std::vector<expr2tc> next;
  for (const cubet &c : cubes)
  {
    cur.push_back(not2tc(fresh.cube_expr(c, false)));
    next.push_back(not2tc(fresh.cube_expr(c, true)));
  }
  for (const expr2tc &l : lemmas)
  {
    cur.push_back(l);
    next.push_back(to_next(l));
  }
  expr2tc inv = conjunction(cur);
  expr2tc inv_next = conjunction(next);

  const bool initiation =
    fresh.solve({fresh.act_init, fresh.act_inv, not2tc(inv)}, "check") ==
    smt_resultt::P_UNSATISFIABLE;
  const bool consecution =
    fresh.solve(
      {fresh.act_inv, fresh.act_trans, inv, not2tc(inv_next)}, "check") ==
    smt_resultt::P_UNSATISFIABLE;
  const bool safety =
    fresh.solve({fresh.act_inv, inv, fresh.bad_literal(0)}, "check") ==
    smt_resultt::P_UNSATISFIABLE;
  log_status(
    "PDR invariant: {} clauses; initiation {}, consecution {}, safety {}",
    cubes.size() + lemmas.size(),
    initiation ? "holds" : "FAILS",
    consecution ? "holds" : "FAILS",
    safety ? "holds" : "FAILS");
  return initiation && consecution && safety;
}

void ts_pdrt::set_oracle(oraclet propose, unsigned calls)
{
  oracle = std::move(propose);
  oracle_calls = calls;
}

expr2tc ts_pdrt::to_next(const expr2tc &e) const
{
  if (is_nil_expr(e))
    return e;
  for (unsigned k = 0; k < component_cur.size(); k++)
    if (e == component_cur[k])
      return component_next[k];
  expr2tc out = e;
  out.get()->Foreach_operand([this](expr2tc &op) { op = to_next(op); });
  return out;
}

std::string ts_pdrt::cti_text()
{
  std::string out;
  for (const auto &[name, component] : scope)
  {
    const expr2tc v = solver->get(component);
    std::string value;
    if (!is_nil_expr(v) && is_constant_int2t(v))
      value = integer2string(to_constant_int2t(v).value);
    else if (!is_nil_expr(v) && is_constant_bool2t(v))
      value = to_constant_bool2t(v).value ? "true" : "false";
    else
      continue;
    out += (out.empty() ? "" : ", ") + name + " = " + value;
  }
  return out;
}

void ts_pdrt::consult_oracle()
{
  const std::string cti = cti_text();
  oracle_calls--;
  log_status("PDR: asking the model about a counterexample to induction");
  auto candidates = oracle(scope, cti, oracle_feedback);
  const size_t proposed = candidates.size();
  std::ostringstream feedback;
  const size_t kept = add_lemmas(std::move(candidates), feedback);
  oracle_feedback = feedback.str();
  log_status(
    "PDR: {} of {} lemma(s) from the model are inductive", kept, proposed);
}

size_t ts_pdrt::add_lemmas(
  std::vector<std::pair<std::string, expr2tc>> candidates,
  std::ostream &feedback)
{
  std::vector<std::pair<std::string, expr2tc>> live;
  for (auto &c : candidates)
    if (!is_bool_type(c.second))
      feedback << "- `" << c.first << "` is not a condition.\n";
    else if (
      solve({act_init, act_inv, not2tc(c.second)}, "lemma") ==
      smt_resultt::P_SATISFIABLE)
      feedback << "- `" << c.first
               << "` does not hold when the loop is first reached.\n";
    else
      live.push_back(std::move(c));

  // Inductive relative to the property, as PDR's frames are: a lemma that
  // holds on every path free of violations still holds at the first one.
  for (bool dropped = true; dropped && !live.empty();)
  {
    dropped = false;
    std::vector<expr2tc> assumptions = lemma_lits;
    assumptions.push_back(act_inv);
    assumptions.push_back(act_trans);
    for (const auto &c : live)
      assumptions.push_back(c.second);
    for (auto it = live.begin(); it != live.end(); ++it)
    {
      std::vector<expr2tc> query = assumptions;
      query.push_back(not2tc(to_next(it->second)));
      if (solve(query, "lemma") == smt_resultt::P_SATISFIABLE)
      {
        feedback << "- `" << it->first
                 << "` is not preserved by one iteration of the loop.\n";
        live.erase(it);
        dropped = true;
        break;
      }
    }
  }

  for (const auto &c : live)
  {
    const expr2tc lit = symbol2tc(
      get_bool_type(), "ts$pdr$lemma$" + std::to_string(lemmas.size()));
    solver->assert_expr(equality2tc(lit, c.second));
    lemmas.push_back(c.second);
    lemma_lits.push_back(lit);
    feedback << "- `" << c.first << "` is inductive and kept.\n";
  }
  return live.size();
}

ts_pdrt::resultt ts_pdrt::run(uint64_t max_frames, unsigned &cex_depth)
{
  try
  {
    if (!build_bits())
      return resultt::unknown;
    const tvt prefix = check_prefix();
    if (prefix.is_false())
    {
      cex_depth = 0;
      return resultt::unsafe;
    }
    if (prefix.is_unknown())
    {
      reason = "the solver could not decide the properties before the loop";
      return resultt::unknown;
    }
    if (ts.bad.empty())
      return resultt::safe;
    if (
      solve({act_init, act_inv, bad_literal(0)}, "bad") ==
      smt_resultt::P_SATISFIABLE)
    {
      cex_depth = 0;
      return resultt::unsafe;
    }

    frames.resize(2);
    level_lits = {expr2tc(), symbol2tc(get_bool_type(), "ts$pdr$level$1")};
    log_status("PDR over {} state bits", bit_of.size());

    while (frames.size() - 1 <= max_frames)
    {
      fine_timet start = current_time();
      unsigned k = frames.size() - 1;
      unsigned ctis = 0;
      while (true)
      {
        std::vector<expr2tc> assumptions = frame(k);
        assumptions.push_back(bad_literal(0));
        if (solve(assumptions, "bad") == smt_resultt::P_UNSATISFIABLE)
          break;
        if (oracle && oracle_calls > 0 && ++ctis == stuck_after)
        {
          consult_oracle();
          // Inductive lemmas that exclude every bad state are an invariant
          // on their own; older frame clauses need not propagate first.
          std::vector<expr2tc> closed = lemma_lits;
          closed.push_back(act_inv);
          closed.push_back(bad_literal(0));
          if (
            !lemmas.empty() &&
            solve(closed, "lemma") == smt_resultt::P_UNSATISFIABLE)
          {
            if (check_invariant(frames.size()))
              return resultt::safe;
            reason = "the invariant PDR found failed its independent check";
            return resultt::unknown;
          }
          // The oracle's queries replace the model, so ask for the CTI again.
          continue;
        }
        if (!block({k, lift(model_cube(), bad_expr), 0}, cex_depth))
          return resultt::unsafe;
      }

      frames.emplace_back();
      level_lits.push_back(
        symbol2tc(get_bool_type(), "ts$pdr$level$" + std::to_string(k + 1)));
      unsigned fixpoint = propagate();

      std::string sizes;
      std::string counts;
      for (unsigned i = 1; i < frames.size(); i++)
        sizes += " " + std::to_string(frames[i].size());
      for (const auto &[kind, stat] : query_stats)
        counts += fmt::format(" {}={}/{:.1f}s", kind, stat.first, stat.second);
      log_status(
        "PDR frame {}: clauses per level{}; {} queries:{} ({}s)",
        k,
        sizes,
        queries,
        counts,
        time2string(current_time() - start));

      if (fixpoint)
      {
        if (check_invariant(fixpoint + 1))
          return resultt::safe;
        reason = "the invariant PDR found failed its independent check";
        return resultt::unknown;
      }
    }
    reason = "frame limit reached";
    return resultt::unknown;
  }
  catch (const std::runtime_error &e)
  {
    reason = e.what();
    return resultt::unknown;
  }
}
