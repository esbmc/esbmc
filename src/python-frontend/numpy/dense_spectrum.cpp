#include <python-frontend/numpy/dense_spectrum.h>

#include <boost/multiprecision/cpp_int.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace dense_spectrum
{
namespace
{
using real = long double;
using vec = std::vector<real>;
using mat = std::vector<vec>;

// LAPACK's eigen and singular value routines are backward stable: their
// results are exact for a matrix within this multiple of ||A|| of A.
constexpr real backward_error = 1e-12L;
// The relations the extended-precision results must satisfy.
constexpr real check_tolerance = 1e-15L;

mat widen(const matrix &m)
{
  mat out;
  for (const auto &row : m)
    out.emplace_back(row.begin(), row.end());
  return out;
}

real frobenius(const mat &m)
{
  real sum = 0;
  for (const vec &row : m)
    for (real x : row)
      sum += x * x;
  return std::sqrt(sum);
}

real dot(const vec &a, const vec &b)
{
  return std::inner_product(a.begin(), a.end(), b.begin(), real(0));
}

vec unit(vec v)
{
  const real length = std::sqrt(dot(v, v));
  for (real &x : v)
    x /= length;
  return v;
}

template <typename T>
std::vector<std::vector<T>> transpose(const std::vector<std::vector<T>> &m)
{
  std::vector<std::vector<T>> t(m[0].size(), std::vector<T>(m.size()));
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = 0; j < m[i].size(); ++j)
      t[j][i] = m[i][j];
  return t;
}

// x with (m - shift I) x = b, by elimination with partial pivoting; a zero
// pivot is replaced by a tiny one, as inverse iteration allows.
vec shifted_solve(mat m, real shift, vec b)
{
  const std::size_t n = m.size();
  for (std::size_t i = 0; i < n; ++i)
    m[i][i] -= shift;
  for (std::size_t k = 0; k < n; ++k)
  {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::fabs(m[i][k]) > std::fabs(m[p][k]))
        p = i;
    std::swap(m[p], m[k]);
    std::swap(b[p], b[k]);
    if (m[k][k] == 0)
      m[k][k] = 1e-30L;
    for (std::size_t i = k + 1; i < n; ++i)
    {
      const real f = m[i][k] / m[k][k];
      for (std::size_t j = k; j < n; ++j)
        m[i][j] -= f * m[k][j];
      b[i] -= f * b[k];
    }
  }
  vec x(n);
  for (std::size_t i = n; i-- > 0;)
  {
    real s = b[i];
    for (std::size_t j = i + 1; j < n; ++j)
      s -= m[i][j] * x[j];
    x[i] = s / m[i][i];
  }
  return x;
}

// The characteristic polynomial's coefficients, lowest degree first, by
// Faddeev-LeVerrier.
template <typename T>
std::vector<T> characteristic_polynomial(const std::vector<std::vector<T>> &a)
{
  using row = std::vector<T>;
  const std::size_t n = a.size();
  row c(n + 1, T(0));
  c[n] = 1;
  std::vector<row> m(n, row(n, T(0)));
  for (std::size_t k = 1; k <= n; ++k)
  {
    std::vector<row> next(n, row(n, T(0)));
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
      {
        for (std::size_t l = 0; l < n; ++l)
          next[i][j] += a[i][l] * m[l][j];
        if (i == j)
          next[i][j] += c[n - k + 1];
      }
    T trace = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t l = 0; l < n; ++l)
        trace += a[i][l] * next[l][i];
    c[n - k] = -trace / T(static_cast<long>(k));
    m = next;
  }
  return c;
}

template <typename T>
std::complex<real> evaluate(const std::vector<T> &c, std::complex<real> z)
{
  std::complex<real> value = 0;
  for (std::size_t i = c.size(); i-- > 0;)
    value = value * z + c[i];
  return value;
}

// The roots of a monic polynomial, by Durand-Kerner.
template <typename T>
std::vector<std::complex<real>> roots(const std::vector<T> &c)
{
  const std::size_t n = c.size() - 1;
  std::vector<std::complex<real>> z(n);
  const std::complex<real> seed(0.4L, 0.9L);
  for (std::size_t i = 0; i < n; ++i)
    z[i] = std::pow(seed, static_cast<int>(i));
  for (int iteration = 0; iteration < 1000; ++iteration)
    for (std::size_t i = 0; i < n; ++i)
    {
      std::complex<real> denominator = 1;
      for (std::size_t j = 0; j < n; ++j)
        if (j != i)
          denominator *= z[i] - z[j];
      z[i] -= evaluate(c, z[i]) / denominator;
    }
  return z;
}

// Newton's method on det(A - lambda I), whose logarithmic derivative is
// -trace((A - lambda I)^-1).
real refine(const mat &a, real lambda)
{
  const std::size_t n = a.size();
  for (int iteration = 0; iteration < 20; ++iteration)
  {
    real trace = 0;
    for (std::size_t j = 0; j < n; ++j)
    {
      vec e(n, 0);
      e[j] = 1;
      trace += shifted_solve(a, lambda, e)[j];
    }
    const real step = 1 / trace;
    lambda += step;
    if (!(std::fabs(step) > 1e-21L))
      break;
  }
  return lambda;
}

vec eigenvector(const mat &a, real lambda)
{
  vec v(a.size(), 1);
  for (int iteration = 0; iteration < 4; ++iteration)
    v = unit(shifted_solve(a, lambda, v));
  return v;
}

real residual(const mat &a, real lambda, const vec &v)
{
  real sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    const real r = dot(a[i], v) - (lambda * v[i]);
    sum += r * r;
  }
  return std::sqrt(sum);
}

[[noreturn]] void
reject_spectrum(const std::string &function, const std::string &reason)
{
  throw std::runtime_error(
    "TypeError: numpy.linalg." + function +
    " of a matrix larger than 2x2 with " + reason + " is not supported");
}

// The eigenvalues of `a` (scaled to unit norm), which must all be real.
vec real_eigenvalues(const std::string &function, const mat &a)
{
  vec values;
  for (const std::complex<real> &root : roots(characteristic_polynomial(a)))
  {
    if (std::fabs(root.imag()) > 1e-6L)
      reject_spectrum(function, "complex eigenvalues");
    values.push_back(refine(a, root.real()));
  }
  std::sort(values.begin(), values.end());
  return values;
}

real smallest_gap(const vec &values)
{
  real gap = INFINITY;
  for (std::size_t k = 0; k + 1 < values.size(); ++k)
    gap = std::min(gap, values[k + 1] - values[k]);
  return gap;
}
} // namespace

eigen_system real_eigen_system(const std::string &function, const matrix &m)
{
  const mat wide = widen(m);
  const real norm = frobenius(wide);
  mat a = wide;
  for (vec &row : a)
    for (real &x : row)
      x /= norm;
  const vec values = real_eigenvalues(function, a);
  const real gap = smallest_gap(values);
  const mat at = transpose(a);
  eigen_system system;
  real conditions = 0;
  std::vector<real> condition;
  for (real lambda : values)
  {
    const vec v = eigenvector(a, lambda);
    const vec w = eigenvector(at, lambda);
    if (!(residual(a, lambda, v) <= check_tolerance))
      reject_spectrum(function, "an eigenvector that cannot be checked");
    condition.push_back(1 / std::fabs(dot(w, v)));
    conditions += condition.back();
    system.values.push_back(static_cast<double>(lambda * norm));
    system.vectors.emplace_back(v.begin(), v.end());
  }
  // First-order perturbation bounds, valid while the eigenvalues stay
  // separated: |d lambda_k| <= kappa_k ||E||, and each eigenvector moves by
  // at most sum_j kappa_j ||E|| / gap.
  if (!(4 * backward_error * conditions < gap))
    reject_spectrum(function, "repeated or ill-conditioned eigenvalues");
  for (real kappa : condition)
    system.value_radius.push_back(
      static_cast<double>(2 * backward_error * kappa * norm));
  const real vector_radius =
    (2 * backward_error * conditions / gap) + backward_error;
  if (function == "eig" && vector_radius > 1e-6L)
    reject_spectrum(function, "ill-conditioned eigenvectors");
  system.vector_radius = static_cast<double>(vector_radius);
  return system;
}

namespace
{
using cplx = std::complex<real>;
using cvec = std::vector<cplx>;
using cmat = std::vector<cvec>;

template <typename T>
cmat as_complex(const std::vector<std::vector<T>> &m)
{
  cmat out;
  for (const auto &row : m)
    out.emplace_back(row.begin(), row.end());
  return out;
}

// x with (m - shift I) x = b for a complex shift, as shifted_solve.
cvec complex_shifted_solve(cmat m, cplx shift, cvec b)
{
  const std::size_t n = m.size();
  for (std::size_t i = 0; i < n; ++i)
    m[i][i] -= shift;
  for (std::size_t k = 0; k < n; ++k)
  {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::abs(m[i][k]) > std::abs(m[p][k]))
        p = i;
    std::swap(m[p], m[k]);
    std::swap(b[p], b[k]);
    if (m[k][k] == cplx(0))
      m[k][k] = 1e-30L;
    for (std::size_t i = k + 1; i < n; ++i)
    {
      const cplx f = m[i][k] / m[k][k];
      for (std::size_t j = k; j < n; ++j)
        m[i][j] -= f * m[k][j];
      b[i] -= f * b[k];
    }
  }
  cvec x(n);
  for (std::size_t i = n; i-- > 0;)
  {
    cplx sum = b[i];
    for (std::size_t j = i + 1; j < n; ++j)
      sum -= m[i][j] * x[j];
    x[i] = sum / m[i][i];
  }
  return x;
}

cvec complex_unit(cvec v)
{
  real sum = 0;
  for (const cplx &x : v)
    sum += std::norm(x);
  const real length = std::sqrt(sum);
  for (cplx &x : v)
    x /= length;
  return v;
}

// Newton's method on det(A - lambda I), as refine, for a complex root.
cplx complex_refine(const cmat &a, cplx lambda)
{
  const std::size_t n = a.size();
  for (int iteration = 0; iteration < 20; ++iteration)
  {
    cplx trace = 0;
    for (std::size_t j = 0; j < n; ++j)
    {
      cvec e(n, 0);
      e[j] = 1;
      trace += complex_shifted_solve(a, lambda, e)[j];
    }
    const cplx step = cplx(1) / trace;
    lambda += step;
    if (!(std::abs(step) > 1e-21L))
      break;
  }
  return lambda;
}

cvec complex_eigenvector(const cmat &a, cplx lambda)
{
  cvec v(a.size(), 1);
  for (int iteration = 0; iteration < 4; ++iteration)
    v = complex_unit(complex_shifted_solve(a, lambda, v));
  return v;
}

real complex_residual(const cmat &a, cplx lambda, const cvec &v)
{
  real sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    cplx r = -lambda * v[i];
    for (std::size_t j = 0; j < a.size(); ++j)
      r += a[i][j] * v[j];
    sum += std::norm(r);
  }
  return std::sqrt(sum);
}

// The eigenvalues of `a` (scaled to unit norm): the real ones refined as
// real numbers, and each complex pair as its upper member and conjugate.
cvec spectrum(const std::string &function, const mat &a)
{
  cvec values;
  for (const cplx &root : roots(characteristic_polynomial(a)))
  {
    if (std::fabs(root.imag()) <= 1e-6L)
      values.emplace_back(refine(a, root.real()), 0);
    else if (root.imag() > 0)
    {
      const cplx lambda = complex_refine(as_complex(a), root);
      values.push_back(lambda);
      values.push_back(std::conj(lambda));
    }
  }
  if (values.size() != a.size())
    reject_spectrum(function, "eigenvalues that cannot be paired");
  return values;
}

// LAPACK scales each eigenvector of a complex eigenvalue so that its
// largest component is real: one normalisation of `v` per component whose
// magnitude is within `slack` of the largest, that component made real.
std::vector<eigenvector_candidate> phase_candidates(const cvec &v, real slack)
{
  real largest = 0;
  for (const cplx &x : v)
    largest = std::max(largest, std::norm(x));
  std::vector<eigenvector_candidate> candidates;
  for (std::size_t k = 0; k < v.size(); ++k)
  {
    if (std::norm(v[k]) < largest - slack)
      continue;
    const cplx phase = std::conj(v[k]) / std::abs(v[k]);
    complex_vector candidate;
    for (const cplx &x : v)
      candidate.emplace_back(x * phase);
    candidate[k] = {static_cast<double>(std::abs(v[k])), 0.0};
    candidates.push_back({candidate, k});
  }
  return candidates;
}

std::vector<eigenvector_candidate>
conjugates(const std::vector<eigenvector_candidate> &candidates)
{
  std::vector<eigenvector_candidate> out = candidates;
  for (eigenvector_candidate &candidate : out)
    for (std::complex<double> &x : candidate.vector)
      x = std::conj(x);
  return out;
}

// The eigenvector candidates of the k-th eigenvalue, given the unit vector
// inverse iteration found for it.
std::vector<eigenvector_candidate> eigenvector_candidates(
  const cvec &values,
  std::size_t k,
  const cvec &v,
  const std::vector<std::vector<eigenvector_candidate>> &earlier,
  real slack)
{
  if (values[k].imag() < 0)
    return conjugates(earlier.back());
  if (values[k].imag() > 0)
    return phase_candidates(v, slack);
  complex_vector real_vector;
  real length = 0;
  for (const cplx &x : v)
    length += x.real() * x.real();
  for (const cplx &x : v)
    real_vector.emplace_back(
      static_cast<double>(x.real() / std::sqrt(length)), 0.0);
  return {{real_vector, v.size()}};
}
} // namespace

namespace
{
real off_diagonal(const mat &a)
{
  real off = 0;
  for (std::size_t p = 0; p < a.size(); ++p)
    for (std::size_t r = p + 1; r < a.size(); ++r)
      off += a[p][r] * a[p][r];
  return off;
}

// The Jacobi rotation that zeroes a[p][r], applied to a's rows and columns
// and to q's columns.
void jacobi_rotation(mat &a, mat &q, std::size_t p, std::size_t r)
{
  const real theta = (a[r][r] - a[p][p]) / (2 * a[p][r]);
  const real t =
    (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(1 + (theta * theta)));
  const real c = 1 / std::sqrt(1 + (t * t));
  const real s = c * t;
  for (mat *columns : {&a, &q})
    for (vec &row : *columns)
    {
      const real kp = row[p];
      const real kr = row[r];
      row[p] = (c * kp) - (s * kr);
      row[r] = (s * kp) + (c * kr);
    }
  for (std::size_t k = 0; k < a.size(); ++k)
  {
    const real pk = a[p][k];
    const real rk = a[r][k];
    a[p][k] = (c * pk) - (s * rk);
    a[r][k] = (s * pk) + (c * rk);
  }
}

symmetric_system jacobi_system(mat a)
{
  const std::size_t n = a.size();
  mat q(n, vec(n, 0));
  for (std::size_t i = 0; i < n; ++i)
    q[i][i] = 1;
  // Cyclic Jacobi: rotations that zero each off-diagonal entry in turn,
  // accumulated in q, whose columns become the eigenvectors.
  for (int sweep = 0; sweep < 60; ++sweep)
  {
    if (off_diagonal(a) <= 1e-40L * frobenius(a) * frobenius(a))
      break;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t r = p + 1; r < n; ++r)
        if (a[p][r] != 0)
          jacobi_rotation(a, q, p, r);
  }
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
    return a[i][i] < a[j][j];
  });
  symmetric_system system;
  for (std::size_t i : order)
  {
    system.values.push_back(static_cast<double>(a[i][i]));
    std::vector<double> v;
    for (const vec &row : q)
      v.push_back(static_cast<double>(row[i]));
    system.vectors.push_back(v);
  }
  return system;
}
} // namespace

symmetric_system symmetric_eigen_system(const matrix &m)
{
  return jacobi_system(widen(m));
}

std::vector<double> symmetric_eigenvalues(const matrix &m)
{
  return symmetric_eigen_system(m).values;
}

bool has_real_spectrum(const matrix &m)
{
  const mat wide = widen(m);
  const real norm = frobenius(wide);
  mat a = wide;
  for (vec &row : a)
    for (real &x : row)
      x /= norm;
  for (const std::complex<real> &root : roots(characteristic_polynomial(a)))
    if (std::fabs(root.imag()) > 1e-6L)
      return false;
  return true;
}

namespace
{
using rational = boost::multiprecision::cpp_rational;
using roots_t = std::vector<std::complex<double>>;

std::vector<rational> exact_characteristic_polynomial(const matrix &m)
{
  std::vector<std::vector<rational>> exact;
  for (const auto &row : m)
    exact.emplace_back(row.begin(), row.end());
  return characteristic_polynomial(exact);
}

// Upper bounds on |p_k - q_k|, lowest degree first, for q = prod_j (x - z_j).
vec coefficient_gaps(const std::vector<rational> &p, const roots_t &z)
{
  std::vector<rational> re{1};
  std::vector<rational> im{0};
  for (const std::complex<double> &root : z)
  {
    const rational a(root.real());
    const rational b(root.imag());
    std::vector<rational> next_re(re.size() + 1);
    std::vector<rational> next_im(im.size() + 1);
    for (std::size_t k = 0; k < re.size(); ++k)
    {
      next_re[k + 1] += re[k];
      next_im[k + 1] += im[k];
      next_re[k] -= a * re[k] - b * im[k];
      next_im[k] -= a * im[k] + b * re[k];
    }
    re = next_re;
    im = next_im;
  }
  vec gaps;
  for (std::size_t k = 0; k < p.size(); ++k)
  {
    const rational gap = abs(p[k] - re[k]) + abs(im[k]);
    gaps.push_back(gap.convert_to<real>() * (1 + 1e-15L));
  }
  return gaps;
}

// Whether the square of half-width h around `center` holds as many
// eigenvalues of every A + E, ||E||_2 <= backward_error * norm with
// norm >= ||A||_2, as of z, A's characteristic polynomial being within
// `gaps` of q = prod_j (x - z_j). By Rouche's theorem it does when
// |det(A + E - xI) - q(x)| < |q(x)| on the square's boundary, where
// |q(x)| >= prod_j dist(z_j, boundary) and the left side is at most
// sum_k gaps_k |x|^k + (||A - xI|| + ||E||)^n - ||A - xI||^n: expanding
// det(A - xI + E) column by column, each of the C(n, k) terms with k columns
// of E is at most ||E||^k ||A - xI||^(n-k) by Hadamard's inequality.
bool holds_its_eigenvalues(
  const roots_t &z,
  const vec &gaps,
  real norm,
  std::complex<real> center,
  real h)
{
  real lower = 1;
  for (const std::complex<double> &root : z)
  {
    const real dx = std::fabs(root.real() - center.real());
    const real dy = std::fabs(root.imag() - center.imag());
    const real inside = h - std::max(dx, dy);
    lower *=
      inside > 0
        ? inside
        : std::hypot(std::max(dx - h, real(0)), std::max(dy - h, real(0)));
  }
  const real reach =
    std::hypot(std::fabs(center.real()) + h, std::fabs(center.imag()) + h);
  real upper = 0;
  real power = 1;
  for (real gap : gaps)
  {
    upper += gap * power;
    power *= reach;
  }
  const std::size_t n = z.size();
  real term = 1;
  for (std::size_t k = 1; k <= n; ++k)
  {
    term *= backward_error * norm * static_cast<real>(n - k + 1) /
            static_cast<real>(k);
    upper += term * std::pow(norm + reach, static_cast<real>(n - k));
  }
  // The margins cover the rounding of these sums and products.
  return lower * (1 - 1e-12L) > upper * (1 + 1e-12L);
}

vec derivative(const vec &c)
{
  vec d;
  for (std::size_t k = 1; k < c.size(); ++k)
    d.push_back(c[k] * static_cast<real>(k));
  return d;
}

// The m-fold root of p that a group of m computed eigenvalues around `mean`
// approximates: a simple root of p's (m - 1)-th derivative, which Newton's
// method finds to full precision where the eigenvalues themselves, roots of
// p, are only accurate to the m-th root of it. `mean` when Newton's method
// leaves the group's `spread` or fails.
std::complex<real>
cluster_root(const vec &p, std::complex<real> mean, std::size_t m, real spread)
{
  vec d = p;
  for (std::size_t k = 1; k < m; ++k)
    d = derivative(d);
  const vec slope = derivative(d);
  std::complex<real> x = mean;
  for (int iteration = 0; iteration < 50; ++iteration)
  {
    const std::complex<real> step = evaluate(d, x) / evaluate(slope, x);
    x -= step;
    if (!(std::abs(step) > 1e-21L * std::abs(x)))
      break;
  }
  return std::abs(x - mean) <= 2 * spread ? x : mean;
}

struct root_group
{
  std::vector<std::size_t> members;
  std::complex<double> center;
  real half = 0;
};

// The smallest half-width tried that certifies the square around `center`,
// or 0, growing by a quarter up to past every eigenvalue.
real certified_half_width(
  std::complex<double> center,
  const roots_t &z,
  const vec &gaps,
  real norm)
{
  for (real h = norm * 1e-15L; h < 4 * norm; h *= 1.25L)
    if (holds_its_eigenvalues(z, gaps, norm, center, h))
      return h;
  return 0;
}

// Whether two groups need merging: one has no square, or their squares meet.
bool must_merge(const root_group &a, const root_group &b)
{
  const real reach = (a.half + b.half) * (1 + 1e-12L);
  const real re = static_cast<real>(a.center.real()) - b.center.real();
  const real im = static_cast<real>(a.center.imag()) - b.center.imag();
  return a.half == 0 || b.half == 0 ||
         (std::fabs(re) <= reach && std::fabs(im) <= reach);
}

// Centres g on the m-fold root of p that its m computed eigenvalues z
// approximate.
void centre(root_group &g, const roots_t &z, const vec &p)
{
  std::complex<real> mean = 0;
  for (std::size_t j : g.members)
    mean += std::complex<real>(z[j]);
  mean /= static_cast<real>(g.members.size());
  real spread = 0;
  for (std::size_t j : g.members)
    spread = std::max(spread, std::abs(mean - std::complex<real>(z[j])));
  const std::complex<real> root =
    g.members.size() > 1 ? cluster_root(p, mean, g.members.size(), spread)
                         : mean;
  g.center = {
    static_cast<double>(root.real()), static_cast<double>(root.imag())};
}

std::optional<std::pair<std::size_t, std::size_t>>
merge_candidate(const std::vector<root_group> &groups)
{
  std::optional<std::pair<std::size_t, std::size_t>> best;
  real closest = INFINITY;
  for (std::size_t a = 0; a < groups.size(); ++a)
    for (std::size_t b = a + 1; b < groups.size(); ++b)
    {
      const real distance = std::abs(groups[a].center - groups[b].center);
      if (must_merge(groups[a], groups[b]) && distance < closest)
      {
        closest = distance;
        best = {a, b};
      }
    }
  return best;
}

// Groups the computed eigenvalues z of m, each with a certified square
// holding only its own members. The eigenvalues of a group are replaced by
// the multiple root they approximate, which is well conditioned where they
// are not; the closest two groups that must merge merge first. Empty when
// not even one square around all of z holds.
std::vector<root_group>
certified_groups(const matrix &m, const roots_t &z, real norm)
{
  const std::vector<rational> p = exact_characteristic_polynomial(m);
  vec approximate;
  for (const rational &c : p)
    approximate.push_back(c.convert_to<real>());
  std::vector<root_group> groups;
  groups.reserve(z.size());
  for (std::size_t j = 0; j < z.size(); ++j)
    groups.push_back({{j}, z[j], 0});
  for (;;)
  {
    roots_t centred(z.size());
    for (root_group &g : groups)
    {
      centre(g, z, approximate);
      for (std::size_t j : g.members)
        centred[j] = g.center;
    }
    const vec gaps = coefficient_gaps(p, centred);
    for (root_group &g : groups)
      g.half = certified_half_width(g.center, centred, gaps, norm);
    if (groups.size() == 1)
      return groups[0].half == 0 ? std::vector<root_group>{} : groups;
    const auto pair = merge_candidate(groups);
    if (!pair)
      return groups;
    root_group &kept = groups[pair->first];
    const root_group &merged = groups[pair->second];
    kept.members.insert(
      kept.members.end(), merged.members.begin(), merged.members.end());
    groups.erase(groups.begin() + pair->second);
  }
}
} // namespace

eigenvalue_squares
eigenvalue_squares_of(const std::string &function, const matrix &m)
{
  const mat wide = widen(m);
  const real norm = frobenius(wide);
  mat a = wide;
  for (vec &row : a)
    for (real &x : row)
      x /= norm;
  roots_t z;
  for (const std::complex<real> &root : roots(characteristic_polynomial(a)))
  {
    // A norm with no finite scale (zero, or past long double's range where
    // that is double) gives non-finite roots, which no square can hold.
    z.emplace_back(
      static_cast<double>(root.real() * norm),
      static_cast<double>(root.imag() * norm));
    if (!std::isfinite(z.back().real()) || !std::isfinite(z.back().imag()))
      reject_spectrum(function, "repeated or ill-conditioned eigenvalues");
  }
  const std::vector<root_group> groups =
    certified_groups(m, z, norm * (1 + 1e-15L));
  if (groups.empty())
    reject_spectrum(function, "repeated or ill-conditioned eigenvalues");
  eigenvalue_squares squares;
  squares.centers.resize(z.size());
  squares.radius.resize(z.size());
  for (const root_group &g : groups)
  {
    // Widened by the program's rounding of centre -/+ radius.
    const real slack = 4 * std::numeric_limits<double>::epsilon() *
                       (std::abs(g.center) + g.half);
    const double radius = static_cast<double>((g.half + slack) * (1 + 1e-12L));
    for (std::size_t j : g.members)
    {
      squares.centers[j] = g.center;
      squares.radius[j] = radius;
    }
  }
  return squares;
}

namespace
{
// The eigenvalues `values` of `a` (scaled to unit norm by `norm`), each
// within the radius its condition allows of LAPACK's, with the unit
// eigenvectors LAPACK may return for it: for a real matrix, a real one for
// a real eigenvalue and the conjugates of the first for the second of a
// pair; for a complex matrix, one per largest component made real.
complex_eigen_system bounded_eigen_system(
  const std::string &function,
  const cmat &a,
  const cvec &values,
  real norm,
  bool real_input)
{
  real gap = INFINITY;
  for (std::size_t i = 0; i < values.size(); ++i)
    for (std::size_t j = i + 1; j < values.size(); ++j)
      gap = std::min(gap, std::abs(values[i] - values[j]));
  const cmat at = transpose(a);
  std::vector<cvec> vectors;
  std::vector<real> condition;
  real conditions = 0;
  for (const cplx &lambda : values)
  {
    const cvec v = complex_eigenvector(a, lambda);
    const cvec w = complex_eigenvector(at, lambda);
    if (!(complex_residual(a, lambda, v) <= check_tolerance))
      reject_spectrum(function, "an eigenvector that cannot be checked");
    cplx product = 0;
    for (std::size_t i = 0; i < v.size(); ++i)
      product += w[i] * v[i];
    // Orthogonal left and right eigenvectors mean an infinitely
    // ill-conditioned (defective) eigenvalue.
    const real overlap = std::abs(product);
    if (!(overlap > 0))
      reject_spectrum(function, "repeated or ill-conditioned eigenvalues");
    condition.push_back(1 / overlap);
    conditions += condition.back();
    vectors.push_back(v);
  }
  if (!(4 * backward_error * conditions < gap))
    reject_spectrum(function, "repeated or ill-conditioned eigenvalues");
  // Making the largest component real turns an error r in each component
  // into at most r (1 + sqrt(n)) more, as that component is at least
  // 1 / sqrt(n).
  const real vector_radius =
    ((2 * backward_error * conditions / gap) + backward_error) *
    (2 + (2 * std::sqrt(static_cast<real>(a.size()))));
  if (function == "eig" && vector_radius > 1e-6L)
    reject_spectrum(function, "ill-conditioned eigenvectors");
  complex_eigen_system system;
  system.vector_radius = static_cast<double>(vector_radius);
  for (std::size_t k = 0; k < values.size(); ++k)
  {
    const cplx value = values[k] * norm;
    system.values.emplace_back(
      static_cast<double>(value.real()), static_cast<double>(value.imag()));
    system.value_radius.push_back(
      static_cast<double>(2 * backward_error * condition[k] * norm));
    system.candidates.push_back(
      real_input
        ? eigenvector_candidates(
            values, k, vectors[k], system.candidates, 8 * vector_radius)
        : phase_candidates(vectors[k], 8 * vector_radius));
  }
  return system;
}

// (A - c)^T (A - c) over the real vectors (Re v, Im v).
mat embedded_gram(const mat &a, std::complex<double> center)
{
  const std::size_t n = a.size();
  mat b(2 * n, vec(2 * n, 0));
  for (std::size_t i = 0; i < n; ++i)
  {
    for (std::size_t j = 0; j < n; ++j)
      b[i][j] = b[n + i][n + j] = a[i][j];
    b[i][i] -= center.real();
    b[n + i][n + i] -= center.real();
    b[i][n + i] = center.imag();
    b[n + i][i] = -center.imag();
  }
  mat gram(2 * n, vec(2 * n, 0));
  for (std::size_t i = 0; i < 2 * n; ++i)
    for (std::size_t j = 0; j < 2 * n; ++j)
      for (std::size_t k = 0; k < 2 * n; ++k)
        gram[i][j] += b[k][i] * b[k][j];
  return gram;
}

// Zeroes the basis entries far below the radius, which only cost the solver
// multiplications, and widens the radius by what they held.
void drop_tiny_entries(eigenvector_space &space)
{
  const real tiny = 1e-3L * space.radius;
  std::vector<real> dropped(space.basis.empty() ? 1 : space.basis[0].size(), 0);
  for (std::vector<double> &vector : space.basis)
    for (std::size_t i = 0; i < vector.size(); ++i)
      if (std::fabs(vector[i]) < tiny)
      {
        dropped[i] += std::fabs(vector[i]) * (1 + 1e-12L);
        vector[i] = 0;
      }
  space.radius = static_cast<double>(
    (space.radius + *std::max_element(dropped.begin(), dropped.end())) *
    (1 + 1e-15L));
}
} // namespace

eigenvector_space eigenvector_space_of(
  const matrix &m,
  const eigenvalue_squares &squares,
  std::size_t k)
{
  const std::complex<double> center = squares.centers[k];
  const double half = squares.radius[k];
  const std::size_t multiplicity =
    std::count(squares.centers.begin(), squares.centers.end(), center);
  const std::size_t n = m.size();
  const mat a = widen(m);
  const real norm = frobenius(a);
  const mat gram = embedded_gram(a, center);
  const symmetric_system s = jacobi_system(gram);
  // A unit pair (lambda, v) exact for A + E has ||(A - c) v|| <= ||E|| +
  // |lambda - c|, so v is within that over sigma of the right singular
  // vectors of A - c below sigma; Jacobi's error tilts them by err / gap.
  const real residual =
    ((2 * backward_error * norm) + (1.5L * half)) * (1 + 1e-12L);
  const real err = 1e-12L * frobenius(gram);
  eigenvector_space space{{}, 1 + 1e-12, 0};
  for (std::size_t d = 2; d <= 2 * multiplicity && d < 2 * n; d += 2)
  {
    const real lower = s.values[d] - err;
    const real gap = s.values[d] - s.values[d - 1] - (2 * err);
    if (lower <= 0 || gap <= 0)
      continue;
    const real radius = (residual / std::sqrt(lower)) + (err / gap) + 1e-13L;
    if (radius >= space.radius)
      continue;
    space.basis.assign(s.vectors.begin(), s.vectors.begin() + d);
    space.radius = static_cast<double>(radius);
    // The coefficients are v's projections on the basis, whose norm is
    // within radius of ||v|| = 1.
    space.coefficient_norm = static_cast<double>(1 - radius - 3e-12L);
    // Small enough: a larger space would only free more coefficients.
    if (radius * radius <= residual / norm)
      break;
  }
  drop_tiny_entries(space);
  return space;
}

complex_eigen_system
complex_eigen_system_of(const std::string &function, const matrix &m)
{
  const mat wide = widen(m);
  const real norm = frobenius(wide);
  mat a = wide;
  for (vec &row : a)
    for (real &x : row)
      x /= norm;
  return bounded_eigen_system(
    function, as_complex(a), spectrum(function, a), norm, true);
}

complex_eigen_system
complex_input_eigen_system(const std::string &function, const complex_matrix &m)
{
  cmat a = as_complex(m);
  real sum = 0;
  for (const cvec &row : a)
    for (const cplx &x : row)
      sum += std::norm(x);
  const real norm = std::sqrt(sum);
  for (cvec &row : a)
    for (cplx &x : row)
      x /= norm;
  cvec values;
  for (const cplx &root : roots(characteristic_polynomial(a)))
    values.push_back(complex_refine(a, root));
  return bounded_eigen_system(function, a, values, norm, false);
}

namespace
{
// One-sided Jacobi: rotates the columns of w (initially A) until they are
// orthogonal, accumulating the rotations in v, so that A v = w.
void orthogonalise_columns(mat &w, mat &v)
{
  const std::size_t n = w[0].size();
  for (int sweep = 0; sweep < 60; ++sweep)
  {
    bool rotated = false;
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = p + 1; q < n; ++q)
      {
        real alpha = 0;
        real beta = 0;
        real gamma = 0;
        for (std::size_t i = 0; i < w.size(); ++i)
        {
          alpha += w[i][p] * w[i][p];
          beta += w[i][q] * w[i][q];
          gamma += w[i][p] * w[i][q];
        }
        if (std::fabs(gamma) <= 1e-21L * std::sqrt(alpha * beta))
          continue;
        rotated = true;
        const real zeta = (beta - alpha) / (2 * gamma);
        const real t = (zeta >= 0 ? 1 : -1) /
                       (std::fabs(zeta) + std::sqrt(1 + (zeta * zeta)));
        const real c = 1 / std::sqrt(1 + (t * t));
        const real s = c * t;
        for (mat *x : {&w, &v})
          for (vec &row : *x)
          {
            const real xp = row[p];
            const real xq = row[q];
            row[p] = (c * xp) - (s * xq);
            row[q] = (s * xp) + (c * xq);
          }
      }
    if (!rotated)
      return;
  }
}

struct jacobi_result
{
  vec sigma;
  mat u, v; // columns as rows: u[k], v[k]
};

// A matrix with at least as many rows as columns.
jacobi_result jacobi_svd(const matrix &m)
{
  const std::size_t n = m[0].size();
  mat w = widen(m);
  mat v(n, vec(n, 0));
  for (std::size_t i = 0; i < n; ++i)
    v[i][i] = 1;
  orthogonalise_columns(w, v);
  const mat wt = transpose(w);
  const mat vt = transpose(v);
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::vector<real> norms;
  for (const vec &column : wt)
    norms.push_back(std::sqrt(dot(column, column)));
  std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
    return norms[i] > norms[j];
  });
  jacobi_result result;
  for (std::size_t k : order)
  {
    result.sigma.push_back(norms[k]);
    result.u.push_back(wt[k]);
    result.v.push_back(vt[k]);
  }
  return result;
}

// A unit vector orthogonal to the orthonormal rows of `basis`, on the side
// `hint` points to.
vec completion(const mat &basis, const vec &hint)
{
  const std::size_t n = hint.size();
  vec best;
  real best_length = -1;
  for (std::size_t e = 0; e < n; ++e)
  {
    vec x(n, 0);
    x[e] = 1;
    for (int pass = 0; pass < 2; ++pass)
      for (const vec &known : basis)
      {
        const real projection = dot(x, known);
        for (std::size_t i = 0; i < n; ++i)
          x[i] -= projection * known[i];
      }
    const real length = std::sqrt(dot(x, x));
    if (length > best_length)
    {
      best = x;
      best_length = length;
    }
  }
  best = unit(best);
  if (dot(best, hint) < 0)
    for (real &x : best)
      x = -x;
  return best;
}

real reconstruction_error(const mat &a, const jacobi_result &r)
{
  real worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = 0; j < a[i].size(); ++j)
    {
      real sum = 0;
      for (std::size_t k = 0; k < r.sigma.size(); ++k)
        sum += r.u[k][i] * r.sigma[k] * r.v[k][j];
      worst = std::max(worst, std::fabs(sum - a[i][j]));
    }
  return worst;
}

real orthogonality_error(const mat &rows)
{
  real worst = 0;
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (std::size_t j = 0; j < rows.size(); ++j)
      worst =
        std::max(worst, std::fabs(dot(rows[i], rows[j]) - (i == j ? 1 : 0)));
  return worst;
}

matrix narrow(const mat &m)
{
  matrix out;
  for (const vec &row : m)
    out.emplace_back(row.begin(), row.end());
  return out;
}

matrix transposed(const matrix &m)
{
  return narrow(transpose(widen(m)));
}

// The number of singular values above the rounding of a matrix of
// Frobenius norm `norm`.
std::size_t numerical_rank(const vec &sigma, real norm)
{
  std::size_t rank = 0;
  while (rank < sigma.size() && sigma[rank] > 2e-12L * norm)
    ++rank;
  return rank;
}

// All `rows` left singular vectors of a matrix with at least as many rows
// as columns: A v / sigma for the first `rank`, which loses accuracy as
// sigma shrinks, so the last one of a square matrix of full rank is the
// unit vector the others fix up to its sign. The others complete an
// orthonormal basis.
void left_vectors(jacobi_result &r, std::size_t rows, std::size_t rank)
{
  const std::size_t n = r.sigma.size();
  const std::size_t computed = rank == rows ? rank - 1 : rank;
  mat basis;
  for (std::size_t k = 0; k < computed; ++k)
    basis.push_back(unit(r.u[k]));
  for (std::size_t k = computed; k < rows; ++k)
    basis.push_back(completion(basis, k < n ? r.u[k] : vec(rows, 0)));
  r.u = basis;
}

matrix rows_from(const mat &m, std::size_t first)
{
  return narrow(mat(m.begin() + first, m.end()));
}
} // namespace

std::vector<double> singular_values_of(const matrix &m)
{
  const vec sigma =
    jacobi_svd(m.size() < m[0].size() ? transposed(m) : m).sigma;
  return std::vector<double>(sigma.begin(), sigma.end());
}

singular_system singular_system_of(const matrix &m, bool full)
{
  if (m.size() < m[0].size())
  {
    singular_system system = singular_system_of(transposed(m), full);
    std::swap(system.u, system.v);
    std::swap(system.u_rest, system.v_rest);
    return system;
  }
  jacobi_result r = jacobi_svd(m);
  const mat a = widen(m);
  const real norm = frobenius(a);
  const std::size_t rank = numerical_rank(r.sigma, norm);
  left_vectors(r, m.size(), rank);
  if (
    !(reconstruction_error(a, r) <= check_tolerance * norm) ||
    !(orthogonality_error(r.u) <= check_tolerance) ||
    !(orthogonality_error(r.v) <= check_tolerance))
    throw std::runtime_error(
      "TypeError: numpy.linalg.svd factors of this matrix cannot be checked");
  const matrix u_rest = rows_from(r.u, rank);
  const matrix v_rest = rows_from(r.v, rank);
  if (!full)
    r.u.resize(r.sigma.size());
  return {
    std::vector<double>(r.sigma.begin(), r.sigma.end()),
    narrow(r.u),
    narrow(r.v),
    rank,
    u_rest,
    v_rest};
}
} // namespace dense_spectrum
