#include <esbmc/ranking_cegis.h>

#include <irep2/irep2_utils.h>
#include <solvers/smt/smt_conv.h>
#include <solvers/solve.h>
#include <util/lang/c_types.h>

#include <algorithm>
#include <cassert>
#include <memory>
#include <string>

namespace
{
using valuest = std::vector<BigInt>;

BigInt dot(const valuest &a, const valuest &b)
{
  BigInt sum = 0;
  for (size_t i = 0; i < a.size(); i++)
    sum += a[i] * b[i];
  return sum;
}

/// The linear program behind maximal_weights: maximise the sum of t_s subject
/// to t_s <= s.w and t_s <= 1 for every sample s, over t >= 0 and w = u - v
/// with u, v >= 0. Setting all variables to 0 is feasible, so the simplex
/// method can start there. Its tableau holds integers over the common
/// denominator @c den (Edmonds' integer pivoting), and Bland's rule keeps it
/// from cycling.
class simplext
{
public:
  simplext(const std::vector<valuest> &samples, size_t _n)
    : n(_n),
      rows(2 * samples.size()),
      cols(2 * _n + samples.size()),
      tab(rows + 1, valuest(cols + 1, BigInt(0)))
  {
    const size_t m = samples.size();
    for (size_t j = 0; j < cols; j++)
      nonbasic.push_back(j);
    for (size_t i = 0; i < rows; i++)
      basic.push_back(cols + i);
    for (size_t i = 0; i < m; i++)
    {
      for (size_t j = 0; j < n; j++)
      {
        tab[i][j] = -samples[i][j];
        tab[i][n + j] = samples[i][j];
      }
      tab[i][2 * n + i] = 1;
      tab[m + i][2 * n + i] = 1;
      tab[m + i][cols] = 1;
      tab[rows][2 * n + i] = -1;
    }
  }

  void maximise()
  {
    for (size_t c = entering(); c != cols; c = entering())
      exchange(leaving(c), c);
  }

  /// The optimal w, times den.
  valuest weights() const
  {
    valuest w(n, BigInt(0));
    for (size_t i = 0; i < rows; i++)
      if (basic[i] < n)
        w[basic[i]] += tab[i][cols];
      else if (basic[i] < 2 * n)
        w[basic[i] - n] -= tab[i][cols];
    return w;
  }

private:
  const size_t n;
  const size_t rows, cols;
  // Column j < cols is a nonbasic variable and row i < rows a basic one; the
  // last row is the objective and the last column the right-hand side.
  // Variables: u, v, t, then the slacks of both constraints.
  std::vector<valuest> tab;
  std::vector<size_t> basic, nonbasic;
  BigInt den = 1;

  /// The column that improves the objective, or cols at the optimum.
  size_t entering() const
  {
    size_t c = cols;
    for (size_t j = 0; j < cols; j++)
      if (tab[rows][j] < 0 && (c == cols || nonbasic[j] < nonbasic[c]))
        c = j;
    return c;
  }

  /// The row that limits how far column @p c can grow.
  size_t leaving(size_t c) const
  {
    size_t r = rows;
    for (size_t i = 0; i < rows; i++)
    {
      if (tab[i][c] <= 0)
        continue;
      if (r == rows)
      {
        r = i;
        continue;
      }
      const BigInt a = tab[i][cols] * tab[r][c], b = tab[r][cols] * tab[i][c];
      if (a < b || (a == b && basic[i] < basic[r]))
        r = i;
    }
    assert(r < rows); // the objective is at most the number of samples
    return r;
  }

  void exchange(size_t r, size_t c)
  {
    const BigInt pivot = tab[r][c];
    for (size_t i = 0; i <= rows; i++)
    {
      if (i == r)
        continue;
      const BigInt factor = tab[i][c];
      for (size_t j = 0; j <= cols; j++)
        if (j != c)
          tab[i][j] = (tab[i][j] * pivot - factor * tab[r][j]) / den;
      tab[i][c] = -factor;
    }
    tab[r][c] = den;
    den = pivot;
    std::swap(basic[r], nonbasic[c]);
  }
};

/// Weights w with s.w >= 0 for every sample s that make the sum of min(s.w, 1)
/// largest, scaled to integers; all zero if no sum but 0 is possible.
valuest maximal_weights(const std::vector<valuest> &samples, size_t n)
{
  simplext program(samples, n);
  program.maximise();
  valuest weights = program.weights();
  BigInt divisor = 0;
  for (const BigInt &w : weights)
    for (BigInt a = w; a != 0;)
    {
      const BigInt remainder = divisor % a;
      divisor = a;
      a = remainder;
    }
  if (divisor < 0)
    divisor = -divisor;
  if (divisor != 0)
    for (BigInt &w : weights)
      w /= divisor;
  return weights;
}

class ranking_searcht
{
public:
  ranking_searcht(
    const std::vector<expr2tc> &state,
    const std::vector<ranking_transitiont> &transitions,
    const optionst &_options,
    const namespacet &_ns)
    : options(_options), ns(_ns)
  {
    // A sum of max_variables terms of at most max_weight * 2^33 (2^65) fits.
    const bool narrow =
      std::all_of(state.begin(), state.end(), [](const expr2tc &v) {
        return is_bool_type(v) || v->type->get_width() <= 32;
      });
    wide = get_int_type(narrow ? 64 : 128);
    for (const expr2tc &v : state)
      terms.push_back(typecast2tc(wide, v));
    for (const ranking_transitiont &t : transitions)
    {
      steps.push_back({t.relation, {}});
      for (size_t i = 0; i < terms.size(); i++)
      {
        expr2tc drop = sub2tc(wide, terms[i], typecast2tc(wide, t.post[i]));
        simplify(drop);
        steps.back().drops.push_back(drop);
      }
    }
  }

  std::optional<std::vector<expr2tc>> search()
  {
    for (const stept &s : steps)
      if (!sample(s, valuest(terms.size(), 0), 1))
        return {};

    for (size_t level = 0; level < max_components; level++)
    {
      const resultt result = add_component();
      if (result == resultt::ranked)
        return measures();
      if (result == resultt::failed)
        return {};
      // What the new component decreases needs nothing from the next ones.
      samples.erase(
        std::remove_if(
          samples.begin(),
          samples.end(),
          [this](const valuest &s) { return dot(components.back(), s) > 0; }),
        samples.end());
    }
    return {};
  }

private:
  struct stept
  {
    expr2tc relation;
    std::vector<expr2tc> drops; // by how much each variable decreases
  };

  static constexpr size_t max_components = 4;
  static constexpr size_t max_samples = 40;
  static constexpr int max_weight = 1 << 20;
  static constexpr size_t max_enumerated = 6; // variables

  const optionst &options;
  const namespacet &ns;
  type2tc wide;
  std::vector<expr2tc> terms;
  std::vector<stept> steps;
  std::vector<valuest> samples;    // drops of transitions still to be ranked
  std::vector<valuest> components; // weights found so far
  bool gave_up = false;            // no answer from the solver, or no budget

  expr2tc constant(const BigInt &v) const
  {
    return constant_int2tc(wide, v);
  }

  expr2tc
  weighted_sum(const valuest &weights, const std::vector<expr2tc> &of) const
  {
    expr2tc sum;
    for (size_t i = 0; i < weights.size(); i++)
    {
      if (weights[i] == 0)
        continue;
      const expr2tc term =
        weights[i] == 1 ? of[i] : mul2tc(wide, constant(weights[i]), of[i]);
      sum = is_nil_expr(sum) ? term : add2tc(wide, sum, term);
    }
    return is_nil_expr(sum) ? constant(0) : sum;
  }

  std::vector<expr2tc> measures() const
  {
    std::vector<expr2tc> out;
    for (const valuest &c : components)
      if (dot(c, c) != 0)
        out.push_back(weighted_sum(c, terms));
    return out;
  }

  /// Solve @p formula and read @p symbols from its model. Returns nothing if it
  /// is unsatisfiable, and sets gave_up if the solver has no usable answer.
  std::optional<valuest>
  solve(const expr2tc &formula, const std::vector<expr2tc> &symbols)
  {
    std::unique_ptr<smt_convt> solver(create_solver("", ns, options));
    solver->assert_expr(formula);
    const smt_resultt result = solver->dec_solve();
    if (result == P_UNSATISFIABLE)
      return {};
    valuest values;
    if (result == P_SATISFIABLE && solver->has_model())
      for (const expr2tc &s : symbols)
      {
        const expr2tc v = solver->get(s);
        if (!is_nil_expr(v) && is_constant_int2t(v))
          values.push_back(to_constant_int2t(v).value);
      }
    if (values.size() == symbols.size())
      return values;
    gave_up = true;
    return {};
  }

  /// Look for a transition of @p s that no component changes and that decreases
  /// the sum with @p weights by less than @p least, and add it to the samples.
  /// One that increases the sum by more than any weight is preferred: if the
  /// solver always answers with the nearest one, each sample can raise a weight
  /// by 1 only. Returns false if the search has to be given up.
  bool sample(const stept &s, const valuest &weights, int least)
  {
    std::vector<expr2tc> conjuncts = {s.relation}, symbols;
    for (const valuest &c : components)
      conjuncts.push_back(equality2tc(weighted_sum(c, s.drops), constant(0)));
    const expr2tc drop = weighted_sum(weights, s.drops);
    conjuncts.push_back(lessthan2tc(drop, constant(least)));
    for (size_t i = 0; i < s.drops.size(); i++)
    {
      symbols.push_back(symbol2tc(wide, "$rank_drop$" + std::to_string(i)));
      conjuncts.push_back(equality2tc(symbols.back(), s.drops[i]));
    }
    if (std::optional<valuest> nearest = solve(conjunction(conjuncts), symbols))
    {
      conjuncts.push_back(lessthan2tc(drop, constant(-2 * max_weight)));
      std::optional<valuest> distant = solve(conjunction(conjuncts), symbols);
      samples.push_back(std::move(distant ? *distant : *nearest));
    }
    gave_up |= samples.size() > max_samples;
    return !gave_up;
  }

  /// How many samples @p weights decrease strictly, or nothing if one
  /// increases.
  std::optional<size_t> ranked(const valuest &weights) const
  {
    size_t strict = 0;
    for (const valuest &s : samples)
    {
      const BigInt sum = dot(weights, s);
      if (sum < 0)
        return {};
      strict += sum > 0;
    }
    return strict;
  }

  /// The weights that decrease the most samples strictly and increase none.
  /// Weights of -1, 0 and 1 carry over to unseen transitions better than a
  /// vertex of the linear program, so prefer them if they do as well.
  valuest guess() const
  {
    const size_t n = terms.size();
    valuest best = maximal_weights(samples, n);
    size_t most = 0;
    if (std::any_of(best.begin(), best.end(), [](const BigInt &w) {
          return w > max_weight || w < -max_weight;
        }))
      best.assign(n, BigInt(0));
    else
      most = *ranked(best);

    size_t combinations = 1;
    for (size_t i = 0; i < n; i++)
      combinations *= 3;
    if (n > max_enumerated)
      return best;
    size_t terms_used = n + 1;
    for (size_t k = 0; k < combinations; k++)
    {
      valuest weights;
      size_t used = 0;
      for (size_t i = 0, rest = k; i < n; i++, rest /= 3)
      {
        weights.push_back(BigInt(static_cast<int>(rest % 3) - 1));
        used += rest % 3 != 1;
      }
      const std::optional<size_t> strict = ranked(weights);
      if (
        strict && *strict >= most && *strict > 0 &&
        (*strict > most || used < terms_used))
      {
        best = std::move(weights);
        most = *strict;
        terms_used = used;
      }
    }
    return best;
  }

  enum class resultt
  {
    ranked,  // every remaining transition decreases the last component
    partial, // some do, and the others leave it unchanged
    failed
  };

  /// Find a component that no transition left unchanged by the earlier ones
  /// increases, and that decreases as many samples as possible.
  resultt add_component()
  {
    while (true)
    {
      const valuest weights = guess();
      const size_t strict = *ranked(weights);
      if (!samples.empty() && strict == 0)
        return resultt::failed;
      const bool all = strict == samples.size();
      const size_t before = samples.size();
      for (const stept &s : steps)
        if (!sample(s, weights, all ? 1 : 0))
          return resultt::failed;
      if (samples.size() != before)
        continue;
      components.push_back(weights);
      return all ? resultt::ranked : resultt::partial;
    }
  }
};
} // namespace

std::optional<std::vector<expr2tc>> synthesize_linear_ranking(
  const std::vector<expr2tc> &state,
  const std::vector<ranking_transitiont> &transitions,
  const optionst &options,
  const namespacet &ns)
{
  constexpr size_t max_variables = 10;
  if (
    state.empty() || state.size() > max_variables ||
    options.get_bool_option("int-encoding"))
    return {};
  return ranking_searcht(state, transitions, options, ns).search();
}
