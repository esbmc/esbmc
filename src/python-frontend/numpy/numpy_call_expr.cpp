#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/math/bounded_math.h>
#include <python-frontend/math/python_math.h>
#include <python-frontend/numpy/ndarray_shape.h>
#include <python-frontend/numpy/numpy_call_expr.h>
#include <python-frontend/numpy/dense_spectrum.h>
#include <python-frontend/numpy/numpy_dtype.h>
#include <python-frontend/numpy/numpy_nditer.h>
#include <python-frontend/numpy/numpy_random.h>
#include <python-frontend/numpy/numpy_reducer_shared.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/math/python_int_overflow.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/irep/expr.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/irep/std_expr.h>
#include <util/irep/std_code.h>
#include <util/irep/std_types.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <climits>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <numeric>
#include <ostream>
#include <unordered_set>

using python_expr::scalar_probe_type;
using python_frontend::ieee_op;

const char *kConstant = "Constant";
const char *kName = "Name";

namespace
{
// V.3: IREP2 expression-construction helpers (exact round-trip of the legacy
// constructors; behaviour-preserving -- migrate_expr already lowers the legacy
// nodes through these same paths downstream). Back-migrated for the legacy
// adjust/goto-convert seam.

// address_of_exprt(obj): result type is pointer-to-obj-type, reproduced by
// address_of2tc(obj2->type, obj2) == pointer_type2tc(obj2->type).
exprt np_address_of(const exprt &obj)
{
  expr2tc obj2;
  migrate_expr(obj, obj2);
  return migrate_expr_back(address_of2tc(obj2->type, obj2));
}

// index_exprt(arr, idx, t): arr is an array-typed numpy result (the 2D row/
// element access below), a permitted index2t source.
exprt np_index(const exprt &arr, const exprt &idx, const typet &t)
{
  expr2tc arr2, idx2;
  migrate_expr(arr, arr2);
  migrate_expr(idx, idx2);
  return migrate_expr_back(index2tc(migrate_type(t), arr2, idx2));
}
} // namespace

struct scalar_value
{
  bool is_complex = false;
  std::complex<double> value = {0.0, 0.0};
};

static bool
try_extract_scalar_constant(const nlohmann::json &node, scalar_value &out);
static bool is_complex_annotated_constant(const nlohmann::json &node);
static nlohmann::json to_json_constant(const scalar_value &v);
static scalar_value apply_complex_binary(
  const std::string &function,
  const scalar_value &lhs,
  const scalar_value &rhs);

static bool numpy_constant_folding_enabled()
{
  return !config.options.get_bool_option("python-no-fold");
}

// A complex literal is serialized with a string value too, told apart by its
// annotation.
static bool is_numpy_string_literal(const nlohmann::json &node)
{
  return node.is_object() && node.value("_type", "") == "Constant" &&
         node.contains("value") && node["value"].is_string() &&
         !is_complex_annotated_constant(node);
}

static bool is_literal_full_fill(const nlohmann::json &fill)
{
  scalar_value value;
  return is_numpy_string_literal(fill) ||
         try_extract_scalar_constant(fill, value);
}

// @p value at every leaf of the array type @p shape.
static exprt filled_array(const typet &shape, const exprt &value)
{
  if (!shape.is_array())
    return value;
  exprt array = gen_zero(shape);
  for (auto &element : array.operands())
    element = filled_array(shape.subtype(), value);
  return array;
}

static bool is_sequence_literal(const nlohmann::json &node)
{
  const std::string type = node.value("_type", std::string());
  return type == "List" || type == "Tuple";
}

// Broadcasting an array fill over a shape known only at run time, or where the
// result is read as a literal, is not modelled.
static void reject_array_full_fill(const nlohmann::json &fill)
{
  if (is_sequence_literal(fill))
    throw std::runtime_error(
      "TypeError: numpy.full() with an array fill value is not supported");
}

static bool
try_exact_integer_power(int64_t base, int64_t exponent, BigInt &result)
{
  if (exponent < 0)
    return false;

  result = python_math::pow_bigint_non_negative(BigInt(base), BigInt(exponent));
  return true;
}

static void throw_negative_integer_power_error()
{
  throw std::runtime_error(
    "ValueError: Integers to negative integer powers are not allowed");
}

static bool overflow_checks_enabled()
{
  return config.options.get_bool_option("overflow-check") ||
         config.options.get_bool_option("unsigned-overflow-check");
}

static void emit_numpy_overflow_assertion(
  python_converter &converter,
  const nlohmann::json &call,
  const symbol_id &function_id)
{
  if (!overflow_checks_enabled())
    return;

  // V.3: build the always-fail overflow assert condition in IREP2.
  code_assertt overflow_assert(migrate_expr_back(gen_false_expr()));
  overflow_assert.location() = converter.get_location_from_decl(call);
  overflow_assert.location().comment(
    "Integer overflow detected in " + function_id.get_function() + "() call");
  converter.add_instruction(overflow_assert);
}

static bool is_numpy_literal_int_node(const nlohmann::json &node)
{
  if (
    node.value("_type", "") == "Constant" && node.contains("value") &&
    node["value"].is_number_integer())
    return true;

  return node.value("_type", "") == "UnaryOp" && node.contains("op") &&
         node["op"].value("_type", "") == "USub" && node.contains("operand") &&
         node["operand"].value("_type", "") == "Constant" &&
         node["operand"].contains("value") &&
         node["operand"]["value"].is_number_integer();
}

static bool is_concrete_transpose_axes(const nlohmann::json &node)
{
  if (is_numpy_literal_int_node(node))
    return true;

  if (node.value("_type", "") != "Tuple" && node.value("_type", "") != "List")
    return false;

  if (!node.contains("elts") || !node["elts"].is_array())
    return false;

  return std::all_of(
    node["elts"].begin(), node["elts"].end(), is_numpy_literal_int_node);
}

static void reject_symbolic_transpose_axes(
  const std::string &function,
  const nlohmann::json &call)
{
  if (
    function == "transpose" && call.contains("args") &&
    call["args"].is_array() && call["args"].size() > 1 &&
    !is_concrete_transpose_axes(call["args"][1]))
    throw std::runtime_error(
      "TypeError: numpy.transpose() axes must be concrete integers");
}

static std::optional<nlohmann::json>
try_build_numpy_arange_list(const nlohmann::json &call)
{
  if (
    !call.is_object() || !call.contains("_type") || call["_type"] != "Call" ||
    !call.contains("func") || !call["func"].is_object() ||
    !call["func"].contains("_type") || call["func"]["_type"] != "Name" ||
    !call["func"].contains("id") || call["func"]["id"] != "arange" ||
    !call.contains("args") || !call["args"].is_array() ||
    call["args"].empty() || call["args"].size() > 3)
  {
    return std::nullopt;
  }

  std::vector<numeric_value> args;
  args.reserve(call["args"].size());
  for (auto arg : call["args"])
  {
    numeric_value value;
    if (!try_extract_numeric_constant(arg, value))
      return std::nullopt;
    args.push_back(value);
  }

  double start = 0.0;
  double stop = 0.0;
  double step = 1.0;
  if (args.size() == 1)
    stop = to_double(args[0]);
  else
  {
    start = to_double(args[0]);
    stop = to_double(args[1]);
    if (args.size() == 3)
      step = to_double(args[2]);
  }

  if (step == 0.0)
    return std::nullopt;

  const bool any_float = std::any_of(
    args.begin(), args.end(), [](const numeric_value &v) { return !v.is_int; });

  nlohmann::json out;
  out["_type"] = "List";
  out["elts"] = nlohmann::json::array();

  if (step > 0.0)
  {
    for (double current = start; current < stop; current += step)
    {
      if (any_float)
        out["elts"].push_back({{"_type", "Constant"}, {"value", current}});
      else
        out["elts"].push_back(
          {{"_type", "Constant"},
           {"value", static_cast<int64_t>(std::llround(current))}});
    }
  }
  else
  {
    for (double current = start; current > stop; current += step)
    {
      if (any_float)
        out["elts"].push_back({{"_type", "Constant"}, {"value", current}});
      else
        out["elts"].push_back(
          {{"_type", "Constant"},
           {"value", static_cast<int64_t>(std::llround(current))}});
    }
  }

  return out;
}

static scalar_value make_real_scalar(double value)
{
  scalar_value out;
  out.is_complex = false;
  out.value = {value, 0.0};
  return out;
}

static scalar_value make_complex_scalar(double real, double imag)
{
  scalar_value out;
  out.is_complex = true;
  out.value = {real, imag};
  return out;
}

static bool
try_extract_scalar_binary(const nlohmann::json &node, scalar_value &out)
{
  if (
    !node.is_object() || !node.contains("_type") || node["_type"] != "BinOp" ||
    !node.contains("op") || !node["op"].is_object() ||
    !node["op"].contains("_type") || !node.contains("left") ||
    !node.contains("right"))
  {
    return false;
  }

  const std::string op_type = node["op"]["_type"];
  if (op_type != "Add" && op_type != "Sub")
    return false;

  scalar_value left;
  scalar_value right;
  if (
    !try_extract_scalar_constant(node["left"], left) ||
    !try_extract_scalar_constant(node["right"], right))
  {
    return false;
  }

  out.is_complex = left.is_complex || right.is_complex;
  out.value =
    op_type == "Add" ? left.value + right.value : left.value - right.value;
  return true;
}

static bool is_complex_annotated_constant(const nlohmann::json &node)
{
  if (!node.is_object())
    return false;
  return node.contains("esbmc_type_annotation") &&
         node["esbmc_type_annotation"] == "complex";
}

static bool
try_extract_scalar_constant(const nlohmann::json &node, scalar_value &out)
{
  if (!node.is_object() || !node.contains("_type"))
    return false;

  const std::string type = node["_type"];
  if (type != "Constant" && type != "UnaryOp" && type != "BinOp")
    return false;

  try
  {
    if (type == "BinOp")
    {
      if (try_extract_scalar_binary(node, out))
        return true;
    }
    if (
      type == "Constant" && node.contains("value") &&
      node["value"].is_boolean())
    {
      out = make_real_scalar(node["value"].get<bool>() ? 1.0 : 0.0);
      return true;
    }
    if (type == "UnaryOp")
    {
      if (!node.contains("operand") || !node["operand"].is_object())
        return false;
      const auto &operand = node["operand"];
      if (is_complex_annotated_constant(operand))
      {
        double real = operand.value("real_value", 0.0);
        double imag = operand.value("imag_value", 0.0);
        if (
          node.contains("op") && node["op"].is_object() &&
          node["op"].contains("_type") && node["op"]["_type"] == "USub")
        {
          real = -real;
          imag = -imag;
        }
        out = make_complex_scalar(real, imag);
        return true;
      }
    }
    else if (is_complex_annotated_constant(node))
    {
      out = make_complex_scalar(
        node.value("real_value", 0.0), node.value("imag_value", 0.0));
      return true;
    }

    numeric_value numeric;
    if (!try_extract_numeric_constant(node, numeric))
      return false;
    out = make_real_scalar(to_double(numeric));
    return true;
  }
  catch (const std::exception &)
  {
    return false;
  }
}

template <typename T>
static bool try_extract_list_1d(
  const nlohmann::json &list_node,
  std::vector<T> &values,
  bool (*extract)(const nlohmann::json &, T &))
{
  if (
    !list_node.is_object() || !list_node.contains("_type") ||
    list_node["_type"] != "List" || !list_node.contains("elts"))
    return false;

  values.clear();
  values.reserve(list_node["elts"].size());
  for (const auto &elem : list_node["elts"])
  {
    T value;
    if (!extract(elem, value))
      return false;
    values.push_back(value);
  }
  return true;
}

template <typename T>
static bool try_extract_list_2d(
  const nlohmann::json &list_node,
  std::vector<std::vector<T>> &values,
  bool (*extract)(const nlohmann::json &, T &))
{
  if (
    !list_node.is_object() || !list_node.contains("_type") ||
    list_node["_type"] != "List" || !list_node.contains("elts"))
    return false;

  values.clear();
  values.reserve(list_node["elts"].size());
  for (const auto &row : list_node["elts"])
  {
    std::vector<T> row_values;
    if (!try_extract_list_1d(row, row_values, extract))
      return false;
    values.push_back(row_values);
  }
  return true;
}

static bool try_extract_scalar_1d_list(
  const nlohmann::json &list_node,
  std::vector<scalar_value> &values)
{
  return try_extract_list_1d(list_node, values, try_extract_scalar_constant);
}

static bool try_extract_scalar_2d_list(
  const nlohmann::json &list_node,
  std::vector<std::vector<scalar_value>> &values)
{
  return try_extract_list_2d(list_node, values, try_extract_scalar_constant);
}

static bool is_square_matrix(
  const std::vector<std::vector<scalar_value>> &values,
  std::size_t &n)
{
  n = values.size();
  if (n == 0)
    return false;
  for (const auto &row : values)
  {
    if (row.size() != n)
      return false;
  }
  return true;
}

// LAPACK factorises with partial pivoting and NumPy's det sums logarithms,
// so neither result is the exact one computed here; these bounds are well
// above the rounding error of either for matrices of order at most 6.
constexpr double lapack_tolerance = 1e-12;

static std::vector<std::vector<double>>
real_matrix(const std::vector<std::vector<scalar_value>> &m)
{
  std::vector<std::vector<double>> out;
  for (const auto &row : m)
  {
    out.emplace_back();
    for (const auto &value : row)
      out.back().push_back(value.value.real());
  }
  return out;
}

static double max_abs(const std::vector<std::vector<double>> &m)
{
  double largest = 0.0;
  for (const auto &row : m)
    for (double value : row)
      largest = std::max(largest, std::fabs(value));
  return largest;
}

static double infinity_norm(const std::vector<std::vector<double>> &m)
{
  double largest = 0.0;
  for (const auto &row : m)
  {
    double sum = 0.0;
    for (double value : row)
      sum += std::fabs(value);
    largest = std::max(largest, sum);
  }
  return largest;
}

// A zero row or column, or two equal rows, make a pivot exactly zero, and
// NumPy's det is then exactly 0.
static bool structurally_singular(const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  for (std::size_t i = 0; i < n; ++i)
  {
    bool zero_row = true, zero_column = true;
    for (std::size_t j = 0; j < n; ++j)
    {
      zero_row = zero_row && m[i][j] == 0.0;
      zero_column = zero_column && m[j][i] == 0.0;
    }
    if (zero_row || zero_column)
      return true;
    for (std::size_t k = i + 1; k < n; ++k)
      if (m[i] == m[k])
        return true;
  }
  return false;
}

static bool is_power_of_two(double value)
{
  int exponent = 0;
  return value != 0.0 && std::fabs(std::frexp(value, &exponent)) == 0.5;
}

// a - b * c with no rounding, or nullopt.
static std::optional<double> exact_update(double a, double b, double c)
{
  const double product = b * c;
  const double result = a - product;
  if (
    !std::isfinite(result) || std::fma(b, c, -product) != 0.0 ||
    (result + product) - a != 0.0 || result - (a - product) != 0.0)
    return std::nullopt;
  return result;
}

// The LU factors with partial pivoting when every step is exact and every
// pivot a power of two: any LAPACK then computes these same factors, so its
// result is the one computed from them. nullopt otherwise.
struct exact_lu_factors
{
  std::vector<std::vector<double>> lu;
  std::vector<std::size_t> rows;
  double sign = 1.0;
};

static std::optional<exact_lu_factors>
exact_lu(const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  exact_lu_factors f{m, {}, 1.0};
  for (std::size_t i = 0; i < n; ++i)
    f.rows.push_back(i);
  for (std::size_t k = 0; k < n; ++k)
  {
    std::size_t pivot = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::fabs(f.lu[i][k]) > std::fabs(f.lu[pivot][k]))
        pivot = i;
    if (!is_power_of_two(f.lu[pivot][k]))
      return std::nullopt;
    if (pivot != k)
    {
      std::swap(f.lu[pivot], f.lu[k]);
      std::swap(f.rows[pivot], f.rows[k]);
      f.sign = -f.sign;
    }
    for (std::size_t i = k + 1; i < n; ++i)
    {
      f.lu[i][k] /= f.lu[k][k];
      for (std::size_t j = k + 1; j < n; ++j)
      {
        const auto updated = exact_update(f.lu[i][j], f.lu[i][k], f.lu[k][j]);
        if (!updated)
          return std::nullopt;
        f.lu[i][j] = *updated;
      }
    }
  }
  return f;
}

// NumPy's det: the sign of the factors times exp of their summed logarithms.
static std::optional<double>
exact_det(const std::vector<std::vector<double>> &m)
{
  const std::optional<exact_lu_factors> f = exact_lu(m);
  if (!f)
    return std::nullopt;
  double sign = f->sign, logarithm = 0.0;
  for (std::size_t i = 0; i < m.size(); ++i)
  {
    sign *= f->lu[i][i] < 0 ? -1.0 : 1.0;
    logarithm += std::log(std::fabs(f->lu[i][i]));
  }
  return sign * std::exp(logarithm);
}

// The solution of m x = b by exact factors and substitutions, or nullopt.
static std::optional<std::vector<double>>
exact_solve(const std::vector<std::vector<double>> &m, std::vector<double> b)
{
  const std::optional<exact_lu_factors> f = exact_lu(m);
  if (!f)
    return std::nullopt;
  const std::size_t n = m.size();
  std::vector<double> x(n);
  for (std::size_t i = 0; i < n; ++i)
    x[i] = b[f->rows[i]];
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < i; ++k)
    {
      const auto updated = exact_update(x[i], f->lu[i][k], x[k]);
      if (!updated)
        return std::nullopt;
      x[i] = *updated;
    }
  for (std::size_t i = n; i-- > 0;)
  {
    for (std::size_t k = i + 1; k < n; ++k)
    {
      const auto updated = exact_update(x[i], f->lu[i][k], x[k]);
      if (!updated)
        return std::nullopt;
      x[i] = *updated;
    }
    x[i] /= f->lu[i][i];
  }
  return x;
}

// The determinant by cofactor expansion along the first row.
static double cofactor_det(const std::vector<std::vector<double>> &m)
{
  if (m.size() == 1)
    return m[0][0];
  double sum = 0.0;
  for (std::size_t j = 0; j < m.size(); ++j)
  {
    std::vector<std::vector<double>> minor;
    for (std::size_t i = 1; i < m.size(); ++i)
    {
      minor.push_back(m[i]);
      minor.back().erase(minor.back().begin() + j);
    }
    sum += (j % 2 ? -1.0 : 1.0) * m[0][j] * cofactor_det(minor);
  }
  return sum;
}

// The sum of the magnitudes of the terms of the determinant.
static double permanent_of_magnitudes(const std::vector<std::vector<double>> &m)
{
  if (m.size() == 1)
    return std::fabs(m[0][0]);
  double sum = 0.0;
  for (std::size_t j = 0; j < m.size(); ++j)
  {
    std::vector<std::vector<double>> minor;
    for (std::size_t i = 1; i < m.size(); ++i)
    {
      minor.push_back(m[i]);
      minor.back().erase(minor.back().begin() + j);
    }
    sum += std::fabs(m[0][j]) * permanent_of_magnitudes(minor);
  }
  return sum;
}

// LU rounds the determinant by about eps times the magnitudes of its terms,
// and NumPy's sum of logarithms by eps times |log det| relative to it.
static double
det_radius(const std::vector<std::vector<double>> &m, double determinant)
{
  const double scale = permanent_of_magnitudes(m);
  const double magnitude = std::fabs(determinant);
  const double logarithm = magnitude > 0 ? std::fabs(std::log(magnitude)) : 0;
  return lapack_tolerance * (scale + magnitude * (1.0 + logarithm));
}

// A solve with A rounds each entry of its result by about
// cond(A) * eps * the largest entry.
static double solve_radius(
  const std::vector<std::vector<double>> &a,
  const std::vector<std::vector<double>> &inverse,
  double largest)
{
  return lapack_tolerance * infinity_norm(a) * infinity_norm(inverse) * largest;
}

// Thrown for a matrix LAPACK factors with a zero pivot, which NumPy reports
// with a LinAlgError the program may catch.
struct singular_matrix_error : std::runtime_error
{
  singular_matrix_error()
    : std::runtime_error("numpy.linalg.LinAlgError: Singular matrix")
  {
  }
};

// Matrices larger than this reject before any result is built: the
// cofactor determinant and every unrolled result grow with the order.
constexpr std::size_t max_linalg_order = 6;
// The products of three svd results that the reconstruction relations of a
// constant matrix may hold (rows x columns x singular values).
constexpr std::size_t max_reconstruction_products = 12;

// The real square matrix a numpy.linalg function reads, checked as NumPy
// checks it: rows of different lengths raise NumPy's ValueError, and a
// non-square, complex or too large matrix rejects.
static std::vector<std::vector<double>> checked_square_matrix(
  const std::string &function,
  const std::vector<std::vector<scalar_value>> &matrix)
{
  for (const auto &row : matrix)
    if (row.size() != matrix.front().size())
      throw std::runtime_error(
        "ValueError: numpy.linalg." + function +
        ": the matrix rows have different lengths");
  std::size_t n = 0;
  if (!is_square_matrix(matrix, n))
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function + " requires a square 2D matrix");
  for (const auto &row : matrix)
    for (const auto &value : row)
      if (value.is_complex)
        throw std::runtime_error(
          "TypeError: numpy.linalg." + function +
          " does not support complex-valued matrices");
  if (n > max_linalg_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function + " supports only matrices up to " +
      std::to_string(max_linalg_order) + "x" +
      std::to_string(max_linalg_order));
  return real_matrix(matrix);
}

// `entry -= factor * pivot_row`, returning the rounding it added: none
// when the product and the difference are exact.
static double eliminate(double &entry, double factor, double pivot_row)
{
  const double product = factor * pivot_row;
  const double difference = entry - product;
  const double back = difference - entry;
  const bool exact = std::fma(factor, pivot_row, -product) == 0.0 &&
                     (entry - (difference - back)) + (-product - back) == 0.0;
  entry = difference;
  return exact ? 0.0
               : DBL_EPSILON * (std::fabs(product) + std::fabs(difference));
}

// A pivot of LU: exactly zero, LAPACK's singular matrix, or within the
// rounding `error` accumulated on it, where LAPACK's own order of operations
// may make it zero; either way no result is built.
static void check_pivot(const std::string &function, double pivot, double error)
{
  if (pivot == 0.0 && error == 0.0)
    throw singular_matrix_error();
  if (std::fabs(pivot) <= 64 * error)
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function +
      " of a matrix within rounding of singular is not supported");
}

// The solution of m x = b for each column b of `rhs`, by Gauss-Jordan
// elimination with partial pivoting as LAPACK's getrf/getrs factor, with a
// running bound on the rounding error of each entry of m.
static std::vector<std::vector<double>> gauss_jordan(
  const std::string &function,
  std::vector<std::vector<double>> m,
  std::vector<std::vector<double>> rhs)
{
  const std::size_t n = m.size();
  std::vector<std::vector<double>> error(n, std::vector<double>(n, 0.0));
  for (std::size_t k = 0; k < n; ++k)
  {
    std::size_t pivot = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (std::fabs(m[i][k]) > std::fabs(m[pivot][k]))
        pivot = i;
    check_pivot(function, m[pivot][k], error[pivot][k]);
    std::swap(m[pivot], m[k]);
    std::swap(error[pivot], error[k]);
    std::swap(rhs[pivot], rhs[k]);
    for (std::size_t i = 0; i < n; ++i)
    {
      if (i == k || m[i][k] == 0.0)
        continue;
      const double factor = m[i][k] / m[k][k];
      const bool exact_factor = std::fma(factor, m[k][k], -m[i][k]) == 0.0;
      const double factor_error =
        std::fabs(factor) *
        (error[i][k] / std::fabs(m[i][k]) + error[k][k] / std::fabs(m[k][k]) +
         (exact_factor ? 0.0 : DBL_EPSILON));
      for (std::size_t j = k; j < n; ++j)
        error[i][j] += eliminate(m[i][j], factor, m[k][j]) +
                       std::fabs(factor) * error[k][j] +
                       std::fabs(m[k][j]) * factor_error;
      for (std::size_t j = 0; j < rhs[i].size(); ++j)
        rhs[i][j] -= factor * rhs[k][j];
    }
  }
  for (std::size_t i = 0; i < n; ++i)
    for (double &value : rhs[i])
      value /= m[i][i];
  return rhs;
}

static std::vector<std::vector<double>> identity_matrix(std::size_t n)
{
  std::vector<std::vector<double>> identity(n, std::vector<double>(n, 0.0));
  for (std::size_t i = 0; i < n; ++i)
    identity[i][i] = 1.0;
  return identity;
}

static bool literal_list_contains_bool(const nlohmann::json &node)
{
  if (!node.is_object())
    return false;
  if (
    node.value("_type", std::string()) == "Constant" &&
    node.contains("value") && node["value"].is_boolean())
  {
    return true;
  }
  if (
    node.value("_type", std::string()) != "List" || !node.contains("elts") ||
    !node["elts"].is_array())
  {
    return false;
  }
  for (const auto &elem : node["elts"])
  {
    if (literal_list_contains_bool(elem))
      return true;
  }
  return false;
}

static scalar_value dot_product_value(
  const std::vector<scalar_value> &lhs,
  const std::vector<scalar_value> &rhs)
{
  scalar_value out = make_real_scalar(0.0);
  for (std::size_t i = 0; i < lhs.size(); ++i)
  {
    out.is_complex = out.is_complex || lhs[i].is_complex || rhs[i].is_complex;
    out.value += lhs[i].value * rhs[i].value;
  }
  return out;
}

static bool fold_literal_dot(
  const nlohmann::json &lhs,
  const nlohmann::json &rhs,
  nlohmann::json &out)
{
  std::vector<scalar_value> lhs_1d;
  std::vector<scalar_value> rhs_1d;
  if (
    try_extract_scalar_1d_list(lhs, lhs_1d) &&
    try_extract_scalar_1d_list(rhs, rhs_1d))
  {
    if (lhs_1d.empty() || rhs_1d.empty())
      throw std::runtime_error(
        "TypeError: numpy.dot does not support empty operands");
    if (lhs_1d.size() != rhs_1d.size())
      throw std::runtime_error("Incompatible shapes for dot product");
    out = to_json_constant(dot_product_value(lhs_1d, rhs_1d));
    return true;
  }

  std::vector<std::vector<scalar_value>> lhs_2d;
  std::vector<std::vector<scalar_value>> rhs_2d;
  if (
    try_extract_scalar_2d_list(lhs, lhs_2d) &&
    try_extract_scalar_2d_list(rhs, rhs_2d))
  {
    if (lhs_2d.empty() || rhs_2d.empty() || lhs_2d[0].empty())
      throw std::runtime_error(
        "TypeError: numpy.dot does not support empty operands");
    const std::size_t n = lhs_2d[0].size();
    const std::size_t p = rhs_2d[0].size();
    if (p == 0)
      throw std::runtime_error(
        "TypeError: numpy.dot does not support empty operands");
    if (n != rhs_2d.size())
      throw std::runtime_error("Incompatible shapes for dot product");

    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (const auto &lhs_row : lhs_2d)
    {
      if (lhs_row.size() != n)
        return false;
      nlohmann::json out_row;
      out_row["_type"] = "List";
      out_row["elts"] = nlohmann::json::array();
      for (std::size_t col = 0; col < p; ++col)
      {
        std::vector<scalar_value> rhs_col;
        rhs_col.reserve(rhs_2d.size());
        for (const auto &rhs_row : rhs_2d)
        {
          if (rhs_row.size() != p)
            return false;
          rhs_col.push_back(rhs_row[col]);
        }
        out_row["elts"].push_back(
          to_json_constant(dot_product_value(lhs_row, rhs_col)));
      }
      out["elts"].push_back(out_row);
    }
    return true;
  }

  if (
    try_extract_scalar_1d_list(lhs, lhs_1d) &&
    try_extract_scalar_2d_list(rhs, rhs_2d))
  {
    if (lhs_1d.empty() || rhs_2d.empty() || rhs_2d[0].empty())
      throw std::runtime_error(
        "TypeError: numpy.dot does not support empty operands");
    const std::size_t p = rhs_2d[0].size();
    if (lhs_1d.size() != rhs_2d.size())
      throw std::runtime_error("Incompatible shapes for dot product");

    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (std::size_t col = 0; col < p; ++col)
    {
      std::vector<scalar_value> rhs_col;
      rhs_col.reserve(rhs_2d.size());
      for (const auto &rhs_row : rhs_2d)
      {
        if (rhs_row.size() != p)
          return false;
        rhs_col.push_back(rhs_row[col]);
      }
      out["elts"].push_back(
        to_json_constant(dot_product_value(lhs_1d, rhs_col)));
    }
    return true;
  }

  if (
    try_extract_scalar_2d_list(lhs, lhs_2d) &&
    try_extract_scalar_1d_list(rhs, rhs_1d))
  {
    if (lhs_2d.empty() || lhs_2d[0].empty() || rhs_1d.empty())
      throw std::runtime_error(
        "TypeError: numpy.dot does not support empty operands");
    const std::size_t n = lhs_2d[0].size();
    if (n != rhs_1d.size())
      throw std::runtime_error("Incompatible shapes for dot product");

    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (const auto &lhs_row : lhs_2d)
    {
      if (lhs_row.size() != n)
        return false;
      out["elts"].push_back(
        to_json_constant(dot_product_value(lhs_row, rhs_1d)));
    }
    return true;
  }

  return false;
}

static bool is_complex_function(const std::string &function)
{
  return function == "real" || function == "imag" || function == "conj" ||
         function == "conjugate" || function == "angle" || function == "abs";
}

static bool is_complex_annotated_scalar_node(const nlohmann::json &node)
{
  if (!node.is_object() || !node.contains("_type"))
    return false;
  if (node["_type"] == "Constant")
    return is_complex_annotated_constant(node);
  if (
    node["_type"] == "UnaryOp" && node.contains("operand") &&
    node["operand"].is_object())
    return is_complex_annotated_constant(node["operand"]);
  return false;
}

static nlohmann::json to_json_constant(const scalar_value &v)
{
  nlohmann::json out;
  out["_type"] = "Constant";
  if (v.is_complex)
  {
    out["value"] = 0.0;
    out["esbmc_type_annotation"] = "complex";
    out["real_value"] = v.value.real();
    out["imag_value"] = v.value.imag();
  }
  else
  {
    out["value"] = v.value.real();
  }
  return out;
}

static scalar_value
apply_complex_unary(const std::string &function, const scalar_value &in)
{
  if (function == "real")
    return make_real_scalar(in.value.real());
  if (function == "imag")
    return make_real_scalar(in.value.imag());
  if (function == "conj" || function == "conjugate")
    return in.is_complex
             ? make_complex_scalar(in.value.real(), -in.value.imag())
             : make_real_scalar(in.value.real());
  if (function == "angle")
    return make_real_scalar(std::atan2(in.value.imag(), in.value.real()));
  if (function == "abs")
    return make_real_scalar(std::abs(in.value));

  throw std::runtime_error("Unsupported Numpy complex unary function");
}

static scalar_value apply_complex_binary(
  const std::string &function,
  const scalar_value &lhs,
  const scalar_value &rhs)
{
  const bool wants_complex = lhs.is_complex || rhs.is_complex;
  if (function == "add")
  {
    const auto result = lhs.value + rhs.value;
    return wants_complex ? make_complex_scalar(result.real(), result.imag())
                         : make_real_scalar(result.real());
  }
  if (function == "subtract")
  {
    const auto result = lhs.value - rhs.value;
    return wants_complex ? make_complex_scalar(result.real(), result.imag())
                         : make_real_scalar(result.real());
  }
  if (function == "multiply")
  {
    const auto result = lhs.value * rhs.value;
    return wants_complex ? make_complex_scalar(result.real(), result.imag())
                         : make_real_scalar(result.real());
  }
  if (function == "divide")
  {
    if (rhs.value.real() == 0.0 && rhs.value.imag() == 0.0)
      throw std::runtime_error(
        wants_complex ? "ZeroDivisionError: complex division by zero"
                      : "ZeroDivisionError: division by zero");

    const auto result = lhs.value / rhs.value;
    return wants_complex ? make_complex_scalar(result.real(), result.imag())
                         : make_real_scalar(result.real());
  }

  throw std::runtime_error("Unsupported Numpy complex binary function");
}

static bool has_complex(const std::vector<scalar_value> &values)
{
  for (const auto &v : values)
  {
    if (v.is_complex)
      return true;
  }
  return false;
}

static dense_spectrum::complex_matrix
complex_matrix_of(const std::vector<std::vector<scalar_value>> &matrix)
{
  dense_spectrum::complex_matrix out;
  for (const auto &row : matrix)
  {
    out.emplace_back();
    for (const auto &value : row)
      out.back().push_back(value.value);
  }
  return out;
}

static bool has_complex(const std::vector<std::vector<scalar_value>> &values)
{
  for (const auto &row : values)
  {
    if (has_complex(row))
      return true;
  }
  return false;
}

static bool is_list_node(const nlohmann::json &node)
{
  return node.is_object() && node.contains("_type") &&
         node["_type"] == "List" && node.contains("elts") &&
         node["elts"].is_array();
}

static std::string format_shape(const std::vector<std::size_t> &shape)
{
  std::ostringstream oss;
  oss << "(";
  for (std::size_t i = 0; i < shape.size(); ++i)
  {
    if (i != 0)
      oss << ", ";
    oss << shape[i];
  }
  if (shape.size() == 1)
    oss << ",";
  oss << ")";
  return oss.str();
}

static void
flatten_json_list(const nlohmann::json &node, std::vector<nlohmann::json> &flat)
{
  if (!is_list_node(node))
  {
    flat.push_back(node);
    return;
  }
  for (const auto &elem : node["elts"])
    flatten_json_list(elem, flat);
}

static nlohmann::json reshape_flat_to_json(
  const std::vector<nlohmann::json> &flat,
  const std::vector<std::size_t> &shape,
  std::size_t dim,
  std::size_t &offset)
{
  if (dim == shape.size())
    return flat.at(offset++);

  nlohmann::json list;
  list["_type"] = "List";
  list["elts"] = nlohmann::json::array();
  for (std::size_t i = 0; i < shape[dim]; ++i)
    list["elts"].push_back(reshape_flat_to_json(flat, shape, dim + 1, offset));
  return list;
}

static bool
get_literal_shape(const nlohmann::json &node, std::vector<std::size_t> &shape)
{
  shape.clear();

  if (!is_list_node(node))
  {
    scalar_value dummy;
    return try_extract_scalar_constant(node, dummy);
  }

  const auto &elts = node["elts"];
  shape.push_back(elts.size());

  if (elts.empty())
    return true;

  std::vector<std::size_t> child_shape;
  if (!get_literal_shape(elts[0], child_shape))
    return false;

  for (std::size_t i = 1; i < elts.size(); ++i)
  {
    std::vector<std::size_t> current_shape;
    if (
      !get_literal_shape(elts[i], current_shape) ||
      current_shape != child_shape)
      return false;
  }

  shape.insert(shape.end(), child_shape.begin(), child_shape.end());
  return true;
}

static std::optional<std::size_t>
normalize_numpy_axis(long long axis, std::size_t rank, bool insertion_axis)
{
  const long long upper =
    static_cast<long long>(rank) + (insertion_axis ? 1 : 0);
  if (axis < 0)
    axis += upper;
  if (axis < 0 || axis >= upper)
    return std::nullopt;
  return static_cast<std::size_t>(axis);
}

static std::optional<std::vector<std::size_t>>
parse_numpy_literal_shape_arg(const nlohmann::json &shape_arg)
{
  std::vector<nlohmann::json> dims;
  if (
    shape_arg.is_object() && shape_arg.contains("_type") &&
    (shape_arg["_type"] == "Tuple" || shape_arg["_type"] == "List") &&
    shape_arg.contains("elts"))
  {
    dims = shape_arg["elts"].get<std::vector<nlohmann::json>>();
  }
  else
  {
    dims.push_back(shape_arg);
  }

  std::vector<std::size_t> shape;
  for (const auto &dim_node : dims)
  {
    if (!is_numpy_literal_int_node(dim_node))
      return std::nullopt;

    numeric_value dim_value;
    if (
      !try_extract_numeric_constant(dim_node, dim_value) || !dim_value.is_int ||
      dim_value.int_value < 0)
      return std::nullopt;
    shape.push_back(static_cast<std::size_t>(dim_value.int_value));
  }

  return shape;
}

enum class scalar_kind
{
  int_like,
  float_like,
  complex_like
};

static scalar_kind get_scalar_kind(const nlohmann::json &node)
{
  if (
    node.contains("_type") && node["_type"] == "BinOp" &&
    node.contains("left") && node["left"].is_object())
  {
    const scalar_kind left_kind = get_scalar_kind(node["left"]);
    const scalar_kind right_kind =
      node.contains("right") && node["right"].is_object()
        ? get_scalar_kind(node["right"])
        : scalar_kind::int_like;

    if (
      left_kind == scalar_kind::complex_like ||
      right_kind == scalar_kind::complex_like)
      return scalar_kind::complex_like;
    if (
      left_kind == scalar_kind::float_like ||
      right_kind == scalar_kind::float_like)
      return scalar_kind::float_like;
    return scalar_kind::int_like;
  }

  if (
    node.contains("_type") && node["_type"] == "UnaryOp" &&
    node.contains("operand") && node["operand"].is_object())
  {
    return get_scalar_kind(node["operand"]);
  }

  if (is_complex_annotated_constant(node))
    return scalar_kind::complex_like;
  if (node.contains("value") && node["value"].is_number_float())
    return scalar_kind::float_like;
  return scalar_kind::int_like;
}

static nlohmann::json make_numeric_constant_json(
  const scalar_value &value,
  scalar_kind kind,
  bool force_float)
{
  nlohmann::json out;
  out["_type"] = "Constant";
  if (kind == scalar_kind::complex_like)
  {
    out["value"] = 0.0;
    out["esbmc_type_annotation"] = "complex";
    out["real_value"] = value.value.real();
    out["imag_value"] = value.value.imag();
    return out;
  }

  if (kind == scalar_kind::float_like || force_float)
    out["value"] = value.value.real();
  else
    out["value"] = static_cast<int64_t>(std::llround(value.value.real()));
  return out;
}

static bool apply_numpy_binary_to_scalars(
  const std::string &function,
  const nlohmann::json &lhs,
  const nlohmann::json &rhs,
  nlohmann::json &out)
{
  scalar_value lhs_scalar;
  scalar_value rhs_scalar;
  if (
    !try_extract_scalar_constant(lhs, lhs_scalar) ||
    !try_extract_scalar_constant(rhs, rhs_scalar))
    return false;

  const scalar_kind lhs_kind = get_scalar_kind(lhs);
  const scalar_kind rhs_kind = get_scalar_kind(rhs);
  const bool wants_complex = lhs_kind == scalar_kind::complex_like ||
                             rhs_kind == scalar_kind::complex_like;
  const bool wants_float =
    wants_complex || lhs_kind == scalar_kind::float_like ||
    rhs_kind == scalar_kind::float_like || function == "divide";

  if (
    function == "power" && lhs_kind == scalar_kind::int_like &&
    rhs_kind == scalar_kind::int_like)
  {
    numeric_value rhs_numeric;
    if (
      try_extract_numeric_constant(rhs, rhs_numeric) &&
      rhs_numeric.int_value < 0)
      throw_negative_integer_power_error();
  }

  if (
    function == "greater" || function == "less" ||
    function == "greater_equal" || function == "less_equal" ||
    function == "equal" || function == "not_equal")
  {
    const double left = lhs_scalar.value.real();
    const double right = rhs_scalar.value.real();
    bool result = false;
    if (function == "greater")
      result = left > right;
    else if (function == "less")
      result = left < right;
    else if (function == "greater_equal")
      result = left >= right;
    else if (function == "less_equal")
      result = left <= right;
    else if (function == "equal")
      result = left == right;
    else
      result = left != right;

    out = {{"_type", "Constant"}, {"value", result}};
    return true;
  }

  if (function == "logical_and" || function == "logical_or")
  {
    const bool left = lhs_scalar.value.real() != 0.0;
    const bool right = rhs_scalar.value.real() != 0.0;
    const bool result =
      function == "logical_and" ? (left && right) : (left || right);
    out = {{"_type", "Constant"}, {"value", result}};
    return true;
  }

  if (!numpy_constant_folding_enabled())
    return false;

  scalar_value result;
  if (wants_complex)
    result = apply_complex_binary(function, lhs_scalar, rhs_scalar);
  else
  {
    if (
      function == "power" && lhs_kind == scalar_kind::int_like &&
      rhs_kind == scalar_kind::int_like)
    {
      numeric_value lhs_numeric;
      numeric_value rhs_numeric;
      if (
        try_extract_numeric_constant(lhs, lhs_numeric) &&
        try_extract_numeric_constant(rhs, rhs_numeric) &&
        rhs_numeric.int_value >= 0)
      {
        BigInt exact_power;
        if (
          try_exact_integer_power(
            lhs_numeric.int_value, rhs_numeric.int_value, exact_power))
        {
          const BigInt min_val = BigInt(std::numeric_limits<int64_t>::min());
          const BigInt max_val = BigInt(std::numeric_limits<int64_t>::max());
          if (exact_power < min_val || exact_power > max_val)
            return false;

          out = {{"_type", "Constant"}, {"value", exact_power.to_int64()}};
          return true;
        }
      }
    }

    const double left = lhs_scalar.value.real();
    const double right = rhs_scalar.value.real();
    double folded = 0.0;

    if (function == "add")
      folded = left + right;
    else if (function == "subtract")
      folded = left - right;
    else if (function == "multiply")
      folded = left * right;
    else if (function == "divide")
    {
      if (right == 0.0)
        return false;
      folded = left / right;
    }
    else if (function == "power")
      folded = std::pow(left, right);
    else if (function == "fmod")
    {
      if (right == 0.0)
        return false;
      folded = std::fmod(left, right);
    }
    else
      return false;

    result = wants_float ? make_real_scalar(folded)
                         : make_real_scalar(std::llround(folded));
  }

  out = make_numeric_constant_json(
    result,
    wants_complex
      ? scalar_kind::complex_like
      : (wants_float ? scalar_kind::float_like : scalar_kind::int_like),
    wants_float && !wants_complex);
  return true;
}

static bool compute_broadcast_shape(
  const std::vector<std::size_t> &lhs_shape,
  const std::vector<std::size_t> &rhs_shape,
  std::vector<std::size_t> &result_shape)
{
  const std::size_t lhs_rank = lhs_shape.size();
  const std::size_t rhs_rank = rhs_shape.size();
  const std::size_t result_rank = std::max(lhs_rank, rhs_rank);

  result_shape.assign(result_rank, 1);

  for (std::size_t i = 0; i < result_rank; ++i)
  {
    const std::size_t lhs_dim = (i < result_rank - lhs_rank)
                                  ? 1
                                  : lhs_shape[i - (result_rank - lhs_rank)];
    const std::size_t rhs_dim = (i < result_rank - rhs_rank)
                                  ? 1
                                  : rhs_shape[i - (result_rank - rhs_rank)];

    if (lhs_dim != rhs_dim && lhs_dim != 1 && rhs_dim != 1)
      return false;

    result_shape[i] = std::max(lhs_dim, rhs_dim);
  }

  return true;
}

static bool fetch_broadcast_leaf(
  const nlohmann::json &node,
  const std::vector<std::size_t> &shape,
  const std::vector<std::size_t> &result_indices,
  nlohmann::json &leaf)
{
  if (!is_list_node(node))
  {
    scalar_value scalar;
    if (!try_extract_scalar_constant(node, scalar))
      return false;
    leaf = node;
    return true;
  }

  const std::size_t offset = result_indices.size() - shape.size();
  const nlohmann::json *current = &node;

  for (std::size_t axis = 0; axis < shape.size(); ++axis)
  {
    const std::size_t result_axis = axis + offset;
    const std::size_t index =
      shape[axis] == 1 ? 0 : result_indices[result_axis];
    current = &(*current)["elts"][index];
  }

  leaf = *current;
  return true;
}

static bool build_broadcast_literal_result(
  const std::string &function,
  const nlohmann::json &lhs,
  const std::vector<std::size_t> &lhs_shape,
  const nlohmann::json &rhs,
  const std::vector<std::size_t> &rhs_shape,
  const std::vector<std::size_t> &result_shape,
  std::vector<std::size_t> &indices,
  std::size_t depth,
  nlohmann::json &out)
{
  if (depth == result_shape.size())
  {
    nlohmann::json lhs_leaf;
    nlohmann::json rhs_leaf;
    if (
      !fetch_broadcast_leaf(lhs, lhs_shape, indices, lhs_leaf) ||
      !fetch_broadcast_leaf(rhs, rhs_shape, indices, rhs_leaf))
      return false;
    return apply_numpy_binary_to_scalars(function, lhs_leaf, rhs_leaf, out);
  }

  out["_type"] = "List";
  out["elts"] = nlohmann::json::array();
  for (std::size_t i = 0; i < result_shape[depth]; ++i)
  {
    indices.push_back(i);
    nlohmann::json child;
    if (!build_broadcast_literal_result(
          function,
          lhs,
          lhs_shape,
          rhs,
          rhs_shape,
          result_shape,
          indices,
          depth + 1,
          child))
      return false;
    out["elts"].push_back(child);
    indices.pop_back();
  }
  return true;
}

static bool build_broadcast_to_literal_result(
  const nlohmann::json &source,
  const std::vector<std::size_t> &source_shape,
  const std::vector<std::size_t> &target_shape,
  std::vector<std::size_t> &indices,
  std::size_t depth,
  nlohmann::json &out)
{
  if (depth == target_shape.size())
    return fetch_broadcast_leaf(source, source_shape, indices, out);

  out["_type"] = "List";
  out["elts"] = nlohmann::json::array();
  for (std::size_t i = 0; i < target_shape[depth]; ++i)
  {
    indices.push_back(i);
    nlohmann::json child;
    if (!build_broadcast_to_literal_result(
          source, source_shape, target_shape, indices, depth + 1, child))
      return false;
    out["elts"].push_back(child);
    indices.pop_back();
  }
  return true;
}

static bool try_extract_numeric_1d_list(
  const nlohmann::json &list_node,
  std::vector<numeric_value> &values)
{
  return try_extract_list_1d(list_node, values, try_extract_numeric_constant);
}

static bool try_extract_numeric_2d_list(
  const nlohmann::json &list_node,
  std::vector<std::vector<numeric_value>> &values)
{
  return try_extract_list_2d(list_node, values, try_extract_numeric_constant);
}

static bool is_finite_numeric_value(const numeric_value &value)
{
  return value.is_int || std::isfinite(value.double_value);
}

static double
numeric_to_key(const nlohmann::json &node, const std::string &diagnostic)
{
  numeric_value value;
  if (
    !try_extract_numeric_constant(node, value) ||
    !is_finite_numeric_value(value))
    throw std::runtime_error(diagnostic);
  return to_double(value);
}

static double numeric_to_sort_key(const nlohmann::json &node)
{
  return numeric_to_key(
    node,
    "TypeError: numpy.sort() currently supports only finite numeric arrays");
}

static nlohmann::json
make_sorted_numeric_list(std::vector<nlohmann::json> elements)
{
  std::stable_sort(
    elements.begin(),
    elements.end(),
    [](const nlohmann::json &lhs, const nlohmann::json &rhs) {
      return numeric_to_sort_key(lhs) < numeric_to_sort_key(rhs);
    });

  nlohmann::json result;
  result["_type"] = "List";
  result["elts"] = std::move(elements);
  return result;
}

static nlohmann::json make_unique_numeric_list(
  std::vector<nlohmann::json> elements,
  const std::string &diagnostic)
{
  std::stable_sort(
    elements.begin(),
    elements.end(),
    [&](const nlohmann::json &lhs, const nlohmann::json &rhs) {
      return numeric_to_key(lhs, diagnostic) < numeric_to_key(rhs, diagnostic);
    });

  std::vector<nlohmann::json> unique_elements;
  for (const auto &element : elements)
  {
    numeric_to_key(element, diagnostic);
    if (
      unique_elements.empty() ||
      numeric_to_key(unique_elements.back(), diagnostic) !=
        numeric_to_key(element, diagnostic))
    {
      unique_elements.push_back(element);
    }
  }

  nlohmann::json result;
  result["_type"] = "List";
  result["elts"] = std::move(unique_elements);
  return result;
}

static double median_of_numeric_elements(
  std::vector<nlohmann::json> elements,
  const std::string &diagnostic)
{
  if (elements.empty())
    throw std::runtime_error(
      "ValueError: numpy.median() input array must be non-empty");

  std::stable_sort(
    elements.begin(),
    elements.end(),
    [&](const nlohmann::json &lhs, const nlohmann::json &rhs) {
      return numeric_to_key(lhs, diagnostic) < numeric_to_key(rhs, diagnostic);
    });

  const std::size_t mid = elements.size() / 2;
  if (elements.size() % 2 == 1)
    return numeric_to_key(elements[mid], diagnostic);

  return (numeric_to_key(elements[mid - 1], diagnostic) +
          numeric_to_key(elements[mid], diagnostic)) /
         2.0;
}

static double percentile_of_numeric_elements(
  std::vector<nlohmann::json> elements,
  double q,
  const std::string &diagnostic)
{
  if (elements.empty())
    throw std::runtime_error(
      "ValueError: numpy.percentile() input array must be non-empty");

  std::stable_sort(
    elements.begin(),
    elements.end(),
    [&](const nlohmann::json &lhs, const nlohmann::json &rhs) {
      return numeric_to_key(lhs, diagnostic) < numeric_to_key(rhs, diagnostic);
    });

  const double rank = (q / 100.0) * static_cast<double>(elements.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(rank));
  const double fraction = rank - static_cast<double>(lower);
  const double lower_value = numeric_to_key(elements[lower], diagnostic);
  const double upper_value = numeric_to_key(elements[upper], diagnostic);
  return lower_value + ((upper_value - lower_value) * fraction);
}

static nlohmann::json make_integer_list(const std::vector<std::size_t> &values)
{
  nlohmann::json result;
  result["_type"] = "List";
  result["elts"] = nlohmann::json::array();
  for (std::size_t value : values)
  {
    nlohmann::json elem;
    elem["_type"] = "Constant";
    elem["value"] = value;
    result["elts"].push_back(elem);
  }
  return result;
}

static std::optional<nlohmann::json>
get_literal_numpy_array_arg(const nlohmann::json &node)
{
  if (!node.is_object() || !node.contains("_type"))
    return std::nullopt;

  if (node["_type"] == "List")
    return node;

  if (
    node["_type"] != "Call" || !node.contains("func") ||
    !node["func"].is_object() || !node["func"].contains("_type") ||
    node["func"]["_type"] != "Attribute" || !node["func"].contains("attr") ||
    node["func"]["attr"] != "array" || !node["func"].contains("value") ||
    !node["func"]["value"].is_object() ||
    node["func"]["value"].value("_type", std::string()) != "Name" ||
    node["func"]["value"].value("id", std::string()) != "np" ||
    !node.contains("args") || node["args"].empty())
  {
    return std::nullopt;
  }

  nlohmann::json literal = node["args"][0];
  if (literal.is_object() && literal.value("_type", std::string()) == "List")
    return literal;
  return std::nullopt;
}

// A literal integer index, allowing a UnaryOp(-x) negation of a literal --
// shared by resolve_literal_numpy_row_view and resolve_literal_numpy_col_view
// so both axes agree on what counts as a resolvable literal index.
static std::optional<int64_t>
parse_literal_signed_index(const nlohmann::json &node)
{
  if (
    node.is_object() && node.value("_type", std::string()) == "Constant" &&
    node.contains("value") && node["value"].is_number_integer())
    return node["value"].get<int64_t>();

  if (
    node.is_object() && node.value("_type", std::string()) == "UnaryOp" &&
    node.contains("op") && node["op"].value("_type", std::string()) == "USub" &&
    node.contains("operand") &&
    node["operand"].value("_type", std::string()) == "Constant" &&
    node["operand"].contains("value") &&
    node["operand"]["value"].is_number_integer())
    return -node["operand"]["value"].get<int64_t>();

  return std::nullopt;
}

// Resolves `base` (following it through its declaration first if it's a
// Name) to the `elts` of a literal 2-D numpy array -- the base-array
// resolution shared by resolve_literal_numpy_row_view and
// resolve_literal_numpy_col_view.
static std::optional<nlohmann::json>
resolve_literal_2d_array_rows(nlohmann::json base, python_converter &converter)
{
  if (base.value("_type", std::string()) == "Name")
  {
    nlohmann::json decl = json_utils::find_var_decl(
      base["id"], converter.current_function_name(), converter.ast());
    if (decl.contains("value") && decl["value"].is_object())
      base = decl["value"];
  }

  std::optional<nlohmann::json> literal = get_literal_numpy_array_arg(base);
  if (!literal || !literal->contains("elts") || !(*literal)["elts"].is_array())
    return std::nullopt;
  return (*literal)["elts"];
}

static std::optional<nlohmann::json>
resolve_literal_numpy_row_view(nlohmann::json arg, python_converter &converter)
{
  if (arg.value("_type", std::string()) == "Name")
  {
    nlohmann::json decl = json_utils::find_var_decl(
      arg["id"], converter.current_function_name(), converter.ast());
    if (decl.contains("value") && decl["value"].is_object())
      arg = decl["value"];
  }

  if (
    !arg.is_object() || arg.value("_type", std::string()) != "Subscript" ||
    !arg.contains("value") || !arg.contains("slice"))
    return std::nullopt;

  std::optional<int64_t> index = parse_literal_signed_index(arg["slice"]);
  if (!index)
    return std::nullopt;

  std::optional<nlohmann::json> rows =
    resolve_literal_2d_array_rows(arg["value"], converter);
  if (!rows)
    return std::nullopt;

  int64_t resolved_index = *index;
  if (resolved_index < 0)
    resolved_index += static_cast<int64_t>(rows->size());
  if (
    resolved_index < 0 || resolved_index >= static_cast<int64_t>(rows->size()))
    return std::nullopt;

  const nlohmann::json &row = (*rows)[static_cast<std::size_t>(resolved_index)];
  if (row.is_object() && row.value("_type", std::string()) == "List")
    return row;
  return std::nullopt;
}

// True for a `Slice` AST node shaped as a bare `:` (no lower/upper/step) --
// the only row-axis spelling resolve_literal_numpy_col_view accepts.
static bool is_bare_slice(const nlohmann::json &node)
{
  return node.value("_type", std::string()) == "Slice" &&
         (!node.contains("lower") || node["lower"].is_null()) &&
         (!node.contains("upper") || node["upper"].is_null()) &&
         (!node.contains("step") || node["step"].is_null());
}

// Extracts column `col_index` (numpy-style, negative indexes from the end)
// from each row of a literal 2-D array's `elts`, building a synthetic 1-D
// List AST node. Declines (nullopt) if a row isn't itself a literal List or
// the column index is out of range for some row.
static std::optional<nlohmann::json>
extract_numpy_literal_column(const nlohmann::json &rows, int64_t col_index)
{
  nlohmann::json column;
  column["_type"] = "List";
  column["elts"] = nlohmann::json::array();
  for (const nlohmann::json &row : rows)
  {
    if (
      row.value("_type", std::string()) != "List" || !row.contains("elts") ||
      !row["elts"].is_array())
      return std::nullopt;

    const auto &cells = row["elts"];
    int64_t resolved_col = col_index;
    if (resolved_col < 0)
      resolved_col += static_cast<int64_t>(cells.size());
    if (resolved_col < 0 || resolved_col >= static_cast<int64_t>(cells.size()))
      return std::nullopt;

    column["elts"].push_back(cells[static_cast<std::size_t>(resolved_col)]);
  }
  return column;
}

// `a[:, j]` over a literal 2-D numpy array: the column-view counterpart of
// resolve_literal_numpy_row_view, sharing its literal-index parsing and
// base-array resolution. Recognizes only a bare `:` (no lower/upper/step)
// on the row axis with a literal integer column index; anything else
// (a genuine bounded slice, a non-literal index) declines.
static std::optional<nlohmann::json>
resolve_literal_numpy_col_view(nlohmann::json arg, python_converter &converter)
{
  if (arg.value("_type", std::string()) == "Name")
  {
    nlohmann::json decl = json_utils::find_var_decl(
      arg["id"], converter.current_function_name(), converter.ast());
    if (decl.contains("value") && decl["value"].is_object())
      arg = decl["value"];
  }

  if (
    !arg.is_object() || arg.value("_type", std::string()) != "Subscript" ||
    !arg.contains("value") || !arg.contains("slice"))
    return std::nullopt;

  const nlohmann::json &slice = arg["slice"];
  if (
    slice.value("_type", std::string()) != "Tuple" || !slice.contains("elts") ||
    !slice["elts"].is_array() || slice["elts"].size() != 2 ||
    !is_bare_slice(slice["elts"][0]))
    return std::nullopt;

  std::optional<int64_t> col_index =
    parse_literal_signed_index(slice["elts"][1]);
  if (!col_index)
    return std::nullopt;

  std::optional<nlohmann::json> rows =
    resolve_literal_2d_array_rows(arg["value"], converter);
  if (!rows)
    return std::nullopt;

  return extract_numpy_literal_column(*rows, *col_index);
}

// Tries resolve_literal_numpy_row_view then resolve_literal_numpy_col_view
// over `arg`, replacing it in place on the first match. Returns whether
// either resolved, so a call site can fall back to its own literal-array
// handling only when both decline. Shared by every literal-view call site
// (reducers, argmin/argmax, median, searchsorted) so row and column views
// stay wired in together instead of drifting apart one call site at a time.
static bool resolve_literal_numpy_row_or_col_view(
  nlohmann::json &arg,
  python_converter &converter)
{
  if (
    std::optional<nlohmann::json> row_view =
      resolve_literal_numpy_row_view(arg, converter))
  {
    arg = std::move(*row_view);
    return true;
  }
  if (
    std::optional<nlohmann::json> col_view =
      resolve_literal_numpy_col_view(arg, converter))
  {
    arg = std::move(*col_view);
    return true;
  }
  return false;
}

static bool is_sorted_numeric_list(
  const nlohmann::json &list,
  const std::string &diagnostic)
{
  const auto &elements = list["elts"];
  for (std::size_t i = 1; i < elements.size(); ++i)
  {
    if (
      numeric_to_key(elements[i], diagnostic) <
      numeric_to_key(elements[i - 1], diagnostic))
      return false;
  }
  return true;
}

static bool is_1d_json_list(const nlohmann::json &list)
{
  if (!is_list_node(list))
    return false;
  for (const auto &element : list["elts"])
  {
    if (is_list_node(element))
      return false;
  }
  return true;
}

static std::size_t searchsorted_position(
  const nlohmann::json &list,
  const nlohmann::json &value_node,
  bool right)
{
  const double value = numeric_to_key(
    value_node,
    "TypeError: numpy.searchsorted() value must be a finite numeric literal");
  const auto &elements = list["elts"];
  for (std::size_t i = 0; i < elements.size(); ++i)
  {
    const double current = numeric_to_key(
      elements[i],
      "TypeError: numpy.searchsorted() array must contain finite numeric "
      "values");
    if (right ? value < current : value <= current)
      return i;
  }
  return elements.size();
}

// `ord` of numpy.linalg.norm: none is the default (2 for vectors, the
// Frobenius norm for matrices) and other any order the frontend does not
// model.
enum class norm_order
{
  none,
  l2,
  l1,
  minus_one,
  minus_two,
  nuclear,
  positive_inf,
  negative_inf,
  frobenius,
  power,
  other
};

// The orders whose matrix norm reads the singular values.
static const std::set<norm_order> spectral_norm_orders = {
  norm_order::l2,
  norm_order::minus_two,
  norm_order::nuclear};

static bool is_numpy_inf_attr(const nlohmann::json &node)
{
  return node.is_object() &&
         node.value("_type", std::string()) == "Attribute" &&
         node.value("attr", std::string()) == "inf" && node.contains("value") &&
         node["value"].is_object() &&
         node["value"].value("_type", std::string()) == "Name" &&
         node["value"].value("id", std::string()) == "np";
}

// `ord` given as None, a string or a number, the number also in `power`;
// nullopt for anything else.
static std::optional<norm_order>
constant_norm_order(const nlohmann::json &node, double &power)
{
  if (node.value("_type", "") == "Constant" && node.contains("value"))
  {
    if (node["value"].is_null())
      return norm_order::none;
    if (node["value"].is_string())
    {
      if (node["value"] == "fro")
        return norm_order::frobenius;
      if (node["value"] == "nuc")
        return norm_order::nuclear;
      return norm_order::other;
    }
  }
  static const std::map<double, norm_order> orders = {
    {1.0, norm_order::l1},
    {2.0, norm_order::l2},
    {-1.0, norm_order::minus_one},
    {-2.0, norm_order::minus_two}};
  numeric_value value;
  if (!try_extract_numeric_constant(node, value))
    return std::nullopt;
  power = to_double(value);
  auto order = orders.find(power);
  return order == orders.end() ? norm_order::power : order->second;
}

static norm_order parse_norm_order(const nlohmann::json &node, double &power)
{
  if (const std::optional<norm_order> order = constant_norm_order(node, power))
    return *order;

  if (is_numpy_inf_attr(node))
    return norm_order::positive_inf;

  if (
    node.is_object() && node.value("_type", std::string()) == "UnaryOp" &&
    node.contains("op") && node["op"].is_object() &&
    node["op"].value("_type", std::string()) == "USub" &&
    node.contains("operand") && is_numpy_inf_attr(node["operand"]))
    return norm_order::negative_inf;

  throw std::runtime_error(
    "TypeError: numpy.linalg.norm order is not supported");
}

static bool is_supported_numpy_unary_math(const std::string &function)
{
  return function == "sin" || function == "cos" || function == "exp" ||
         function == "sqrt" || function == "arctan" || function == "arccos" ||
         function == "arcsin" || function == "tan" || function == "log" ||
         function == "log2" || function == "log10" || function == "sinh" ||
         function == "cosh" || function == "tanh" || function == "rint";
}

static double apply_numpy_unary_math(const std::string &function, double value)
{
  if (function == "floor")
    return std::floor(value);
  if (function == "fabs")
    return std::fabs(value);
  if (function == "trunc")
    return std::trunc(value);
  return bounded_math::host_value(function, value);
}

static bool should_fallback_to_numpy_model(const std::string &function)
{
  return function == "arcsin" || function == "tan" || function == "log" ||
         function == "log2" || function == "log10" || function == "sinh" ||
         function == "cosh" || function == "tanh" || function == "rint" ||
         function == "remainder" || function == "nextafter" ||
         function == "modf" || function == "frexp" || function == "isclose" ||
         function == "copysign" || function == "fmin" || function == "fmax" ||
         function == "round";
}

static exprt fold_numpy_unary_constant_list(
  python_converter &converter,
  const std::string &function,
  const nlohmann::json &arg)
{
  std::vector<numeric_value> values_1d;
  if (try_extract_numeric_1d_list(arg, values_1d))
  {
    nlohmann::json out;
    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (const auto &value : values_1d)
    {
      nlohmann::json elem;
      elem["_type"] = "Constant";
      elem["value"] = apply_numpy_unary_math(function, to_double(value));
      out["elts"].push_back(elem);
    }
    return converter.get_expr(out);
  }

  std::vector<std::vector<numeric_value>> values_2d;
  if (try_extract_numeric_2d_list(arg, values_2d))
  {
    nlohmann::json out;
    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (const auto &row_values : values_2d)
    {
      nlohmann::json row;
      row["_type"] = "List";
      row["elts"] = nlohmann::json::array();
      for (const auto &value : row_values)
      {
        nlohmann::json elem;
        elem["_type"] = "Constant";
        elem["value"] = apply_numpy_unary_math(function, to_double(value));
        row["elts"].push_back(elem);
      }
      out["elts"].push_back(row);
    }
    return converter.get_expr(out);
  }

  throw std::runtime_error("Unsupported Numpy call: " + function);
}

static nlohmann::json build_constant_node(const numeric_value &value)
{
  nlohmann::json node;
  node["_type"] = "Constant";
  if (value.is_int)
    node["value"] = value.int_value;
  else
    node["value"] = value.double_value;
  return node;
}

static nlohmann::json build_filled_array_literal(
  const std::vector<std::size_t> &dims,
  std::size_t dim_index,
  const numeric_value &fill)
{
  nlohmann::json node;
  node["_type"] = "List";
  node["elts"] = nlohmann::json::array();
  const bool innermost = dim_index + 1 == dims.size();
  for (std::size_t i = 0; i < dims[dim_index]; ++i)
    node["elts"].push_back(
      innermost ? build_constant_node(fill)
                : build_filled_array_literal(dims, dim_index + 1, fill));
  return node;
}

static std::vector<std::size_t>
extract_constructor_shape_dims(const nlohmann::json &shape_node)
{
  std::vector<std::size_t> dims;

  numeric_value scalar;
  if (
    try_extract_numeric_constant(shape_node, scalar) && scalar.is_int &&
    scalar.int_value >= 0)
  {
    dims.push_back(static_cast<std::size_t>(scalar.int_value));
    return dims;
  }

  if (
    shape_node.is_object() &&
    (shape_node.value("_type", std::string()) == "Tuple" ||
     shape_node.value("_type", std::string()) == "List") &&
    shape_node.contains("elts") && shape_node["elts"].is_array())
  {
    for (const auto &elem : shape_node["elts"])
    {
      numeric_value dim_value;
      if (
        !try_extract_numeric_constant(elem, dim_value) || !dim_value.is_int ||
        dim_value.int_value < 0)
      {
        dims.clear();
        return dims;
      }
      dims.push_back(static_cast<std::size_t>(dim_value.int_value));
    }
  }

  return dims;
}

// Reconstructs the equivalent literal List (or nested List-of-List) AST that
// a shape-based numpy constructor call (zeros/ones/full/eye/identity) would
// need to produce the same concrete array np.array(<literal>) would build.
// Several numpy helpers (transpose's Name-branch, the sum/mean/reducer
// dispatch) resolve a variable's declaration only as far as a literal
// np.array(<literal>) call and reuse that literal for everything downstream;
// blindly reusing the first call argument for ANY constructor call
// misreads a shape/size argument as array data for constructors whose first
// argument is not the array data itself (e.g. np.zeros((2, 3))'s args[0] is
// the shape tuple, not two rows of data). Declines (returns nullopt) rather
// than guessing for anything not explicitly modelled here, including a call
// carrying keyword arguments such as dtype= (ADR-NP principle 3: reject
// explicitly instead of applying a silently different semantics).
static std::optional<nlohmann::json>
materialize_zeros_ones(const std::string &ctor, const nlohmann::json &args)
{
  if (args.empty())
    return std::nullopt;
  std::vector<std::size_t> dims = extract_constructor_shape_dims(args[0]);
  // Rank capped at 8 as a sanity bound (real numpy arrays are rarely, if
  // ever, higher-rank than this); callers needing a tighter, shape-specific
  // limit (e.g. transpose's 2D-only support) apply their own on top.
  if (dims.empty() || dims.size() > 8)
    return std::nullopt;
  // Matches the real zeros()/ones() creation path: no dtype= means a
  // floating-point fill (make_numpy_typed_constant with an empty dtype
  // always returns a floating-point JSON value).
  const numeric_value fill = make_float_value(ctor == "zeros" ? 0.0 : 1.0);
  return build_filled_array_literal(dims, 0, fill);
}

static std::optional<nlohmann::json>
materialize_array(const nlohmann::json &args)
{
  if (args.empty())
    return std::nullopt;
  return get_literal_numpy_array_arg(args[0]);
}

static std::optional<nlohmann::json>
materialize_full(const nlohmann::json &args)
{
  if (args.size() < 2)
    return std::nullopt;
  std::vector<std::size_t> dims = extract_constructor_shape_dims(args[0]);
  numeric_value fill;
  if (
    dims.empty() || dims.size() > 8 ||
    !try_extract_numeric_constant(args[1], fill))
    return std::nullopt;
  return build_filled_array_literal(dims, 0, fill);
}

static std::optional<nlohmann::json>
materialize_eye_identity(const std::string &ctor, const nlohmann::json &args)
{
  if (args.empty() || (ctor == "eye" && args.size() > 1))
    return std::nullopt;
  numeric_value n_value;
  if (
    !try_extract_numeric_constant(args[0], n_value) || !n_value.is_int ||
    n_value.int_value < 0)
    return std::nullopt;
  const std::size_t n = static_cast<std::size_t>(n_value.int_value);
  // Matches the real eye()/identity() creation path: 1/0 built from a
  // plain C++ int literal, i.e. an integer dtype (not float64, unlike
  // real NumPy's default -- see make_constant() in the creation path).
  nlohmann::json node;
  node["_type"] = "List";
  node["elts"] = nlohmann::json::array();
  for (std::size_t i = 0; i < n; ++i)
  {
    nlohmann::json row;
    row["_type"] = "List";
    row["elts"] = nlohmann::json::array();
    for (std::size_t j = 0; j < n; ++j)
      row["elts"].push_back(
        build_constant_node(make_int_value(i == j ? 1 : 0)));
    node["elts"].push_back(row);
  }
  return node;
}

// The points of linspace(start, stop, num, endpoint) as NumPy computes them:
// start + i * step, with the last point set to stop when it is included.
static std::vector<double>
linspace_points(double start, double stop, std::size_t num, bool endpoint)
{
  const std::size_t div = endpoint ? num - 1 : num;
  const double step = div > 0 ? (stop - start) / static_cast<double>(div) : 0.0;
  std::vector<double> points;
  for (std::size_t i = 0; i < num; ++i)
    points.push_back(static_cast<double>(i) * step + start);
  if (endpoint && num > 1)
    points.back() = stop;
  return points;
}

static constexpr std::size_t max_materialized_linspace_points = 10000;

// linspace()'s num: a constant, non-negative integer, 50 when absent.
static std::size_t linspace_num(const nlohmann::json &num_node)
{
  if (num_node.is_null())
    return 50;
  numeric_value num;
  if (!try_extract_numeric_constant(num_node, num))
    throw std::runtime_error(
      "TypeError: numpy.linspace() requires a constant num");
  if (!num.is_int)
    throw std::runtime_error(
      "TypeError: 'float' object cannot be interpreted as an integer");
  if (num.int_value < 0)
    throw std::runtime_error(
      "ValueError: Number of samples, " + std::to_string(num.int_value) +
      ", must be non-negative.");
  if (
    static_cast<std::size_t>(num.int_value) > max_materialized_linspace_points)
    throw std::runtime_error(
      "TypeError: numpy.linspace() num exceeds the supported element limit "
      "of " +
      std::to_string(max_materialized_linspace_points));
  return static_cast<std::size_t>(num.int_value);
}

// linspace()'s endpoint=: a constant bool, true when absent.
static bool linspace_endpoint(const nlohmann::json &call_node)
{
  for (const auto &kw : call_node.value("keywords", nlohmann::json::array()))
  {
    if (kw.value("arg", std::string()) != "endpoint")
      continue;
    if (!kw["value"].contains("value") || !kw["value"]["value"].is_boolean())
      throw std::runtime_error(
        "TypeError: numpy.linspace() requires a constant boolean endpoint");
    return kw["value"]["value"].get<bool>();
  }
  return true;
}

static std::optional<nlohmann::json>
materialize_linspace(const nlohmann::json &args, bool endpoint)
{
  if (args.size() < 2 || args.size() > 3)
    return std::nullopt;
  numeric_value start_v;
  numeric_value stop_v;
  if (
    !try_extract_numeric_constant(args[0], start_v) ||
    !try_extract_numeric_constant(args[1], stop_v))
    return std::nullopt;
  const std::size_t num =
    linspace_num(args.size() == 3 ? args[2] : nlohmann::json());
  nlohmann::json node;
  node["_type"] = "List";
  node["elts"] = nlohmann::json::array();
  for (double point :
       linspace_points(to_double(start_v), to_double(stop_v), num, endpoint))
    node["elts"].push_back(build_constant_node(make_float_value(point)));
  return node;
}

// Exact int64 arithmetic: routing an all-integer arange() call through
// double (as materialize_arange_float() does) silently loses precision and
// can drift the termination point past 2^53.
static nlohmann::json
materialize_arange_int(int64_t start, int64_t stop, int64_t step)
{
  nlohmann::json node;
  node["_type"] = "List";
  node["elts"] = nlohmann::json::array();
  if (step > 0)
    for (int64_t current = start; current < stop; current += step)
      node["elts"].push_back(build_constant_node(make_int_value(current)));
  else
    for (int64_t current = start; current > stop; current += step)
      node["elts"].push_back(build_constant_node(make_int_value(current)));
  return node;
}

// NumPy computes an arange() with float arguments as length =
// ceil((stop - start) / step) and element i = start + i * step, rather than
// repeatedly accumulating current += step. Accumulation drifts under
// floating-point rounding and can add a spurious trailing element (e.g.
// arange(0.0, 1.0, 0.1) accumulated to 11 elements here vs NumPy's 10).
static nlohmann::json
materialize_arange_float(double start, double stop, double step)
{
  nlohmann::json node;
  node["_type"] = "List";
  node["elts"] = nlohmann::json::array();

  const double count_d = std::ceil((stop - start) / step);
  if (count_d <= 0.0)
    return node;

  // NumPy's fill steps by the difference of the first two elements, which
  // in floating point need not equal step.
  const double delta = (start + step) - start;
  const auto count = static_cast<std::size_t>(count_d);
  for (std::size_t i = 0; i < count; ++i)
    node["elts"].push_back(build_constant_node(
      make_float_value(start + static_cast<double>(i) * delta)));
  return node;
}

// Keeps the fast literal-materialization path itself cheap and any
// downstream verification within the regression suite's timeout: a range
// with more elements than this still hits the pre-existing ADR-NP-004
// scalability wall documented in the numpy roadmap (arrays are fully
// unrolled) whether materialized here or via the operational model, so
// declining early avoids building an oversized literal list up front (e.g.
// np.arange(1000000) would otherwise allocate a million-element JSON list
// unconditionally, before any downstream cost is even considered).
static constexpr std::size_t max_materialized_arange_elements = 10000;

enum class arange_decline_reason
{
  none,
  bad_arity,
  non_constant,
  zero_step,
  too_many_elements,
};

struct arange_materialize_result
{
  std::optional<nlohmann::json> list;
  arange_decline_reason reason = arange_decline_reason::none;
};

static arange_materialize_result
materialize_arange_ex(const nlohmann::json &args)
{
  arange_materialize_result result;
  if (!args.is_array() || args.empty() || args.size() > 3)
  {
    result.reason = arange_decline_reason::bad_arity;
    return result;
  }

  std::vector<numeric_value> values;
  values.reserve(args.size());
  for (const auto &a : args)
  {
    numeric_value v;
    if (!try_extract_numeric_constant(a, v))
    {
      result.reason = arange_decline_reason::non_constant;
      return result;
    }
    values.push_back(v);
  }

  numeric_value start_v = make_int_value(0);
  numeric_value stop_v = values[0];
  numeric_value step_v = make_int_value(1);
  if (values.size() >= 2)
  {
    start_v = values[0];
    stop_v = values[1];
  }
  if (values.size() == 3)
    step_v = values[2];

  if (to_double(step_v) == 0.0)
  {
    result.reason = arange_decline_reason::zero_step;
    return result;
  }

  const double count =
    std::ceil((to_double(stop_v) - to_double(start_v)) / to_double(step_v));
  if (count > static_cast<double>(max_materialized_arange_elements))
  {
    result.reason = arange_decline_reason::too_many_elements;
    return result;
  }

  // Matches the real arange() creation path: an int dtype unless any
  // argument is float.
  const bool any_float =
    std::any_of(values.begin(), values.end(), [](const numeric_value &v) {
      return !v.is_int;
    });
  result.list = any_float
                  ? materialize_arange_float(
                      to_double(start_v), to_double(stop_v), to_double(step_v))
                  : materialize_arange_int(
                      start_v.int_value, stop_v.int_value, step_v.int_value);
  return result;
}

static std::optional<nlohmann::json>
materialize_arange(const nlohmann::json &args)
{
  return materialize_arange_ex(args).list;
}

static bool is_numpy_integer_dtype(const std::string &dtype);
static bool is_numpy_float_dtype(const std::string &dtype);
static nlohmann::json make_numpy_typed_constant(
  const scalar_value &value,
  const std::string &dtype,
  bool integral);

// @p value reduced modulo the width of the integer dtype @p dtype, the
// wraparound of NumPy's integer arithmetic.
static nlohmann::json
wrap_to_numpy_integer(uint64_t value, const std::string &dtype)
{
  const int bits = std::stoi(dtype.substr(dtype.find("int") + 3));
  if (bits < 64)
  {
    value &= (uint64_t{1} << bits) - 1;
    if (dtype[0] != 'u' && (value >> (bits - 1)) != 0)
      value |= ~((uint64_t{1} << bits) - 1);
  }
  if (dtype[0] == 'u')
    return {{"_type", "Constant"}, {"value", value}};
  return {{"_type", "Constant"}, {"value", static_cast<int64_t>(value)}};
}

// NumPy fills an arange() in its dtype: the first element is start and the
// step is the difference of the first two elements, both cast to the dtype,
// so the elements keep that cast and an integer range wraps at the dtype's
// width.
static nlohmann::json arange_in_dtype(
  const nlohmann::json &args,
  std::size_t count,
  const std::string &dtype)
{
  numeric_value first;
  const bool from_zero = args.size() < 2;
  if (!from_zero)
    try_extract_numeric_constant(args[0], first);
  const double start = from_zero ? 0.0 : to_double(first);
  numeric_value step_value = make_int_value(1);
  if (args.size() == 3)
    try_extract_numeric_constant(args[2], step_value);
  const bool integral = (from_zero || first.is_int) && step_value.is_int;
  const nlohmann::json head =
    make_numpy_typed_constant(make_real_scalar(start), dtype, integral);
  const nlohmann::json next = make_numpy_typed_constant(
    make_real_scalar(start + to_double(step_value)), dtype, integral);
  nlohmann::json list = {{"_type", "List"}, {"elts", nlohmann::json::array()}};
  for (std::size_t i = 0; i < count; ++i)
  {
    if (is_numpy_integer_dtype(dtype))
    {
      const auto v0 = head["value"].get<int64_t>();
      const auto delta = static_cast<uint64_t>(next["value"].get<int64_t>()) -
                         static_cast<uint64_t>(v0);
      list["elts"].push_back(
        wrap_to_numpy_integer(static_cast<uint64_t>(v0) + i * delta, dtype));
    }
    else
    {
      const double v0 = head["value"].get<double>();
      const double delta = next["value"].get<double>() - v0;
      list["elts"].push_back(build_constant_node(
        make_float_value(v0 + static_cast<double>(i) * delta)));
    }
  }
  return list;
}

// arange() of the constant @p args in @p dtype, or nullopt when it is not
// materialized.
static std::optional<nlohmann::json>
materialize_arange_dtype(const nlohmann::json &args, const std::string &dtype)
{
  std::optional<nlohmann::json> list = materialize_arange(args);
  if (!list || dtype.empty())
    return list;
  if (!is_numpy_integer_dtype(dtype) && !is_numpy_float_dtype(dtype))
    throw std::runtime_error(
      "TypeError: numpy.arange() with a " + dtype + " dtype is not supported");
  return arange_in_dtype(args, (*list)["elts"].size(), dtype);
}

// Defined further down (dtype parsing/casting lives next to get_dtype());
// forward-declared here so materialize_numpy_constructor_array can apply a
// dtype= keyword instead of just tolerating its absence.
static bool is_numpy_integer_dtype(const std::string &dtype);
static nlohmann::json cast_numpy_literal_to_dtype(
  const nlohmann::json &node,
  const std::string &dtype);
static nlohmann::json cast_numpy_linspace_literal_to_dtype(
  const nlohmann::json &node,
  const std::string &dtype);

// The normalized dtype= of @p call_node, or "" when it has none.
static std::string constructor_dtype_name(
  const nlohmann::json &call_node,
  const nlohmann::json &ast)
{
  for (const auto &kw : call_node.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", std::string()) == "dtype")
      return extract_numpy_dtype_name(kw["value"], ast);
  return {};
}

// dtype= and linspace()'s endpoint= are the keywords materialize_numpy_
// constructor_array() understands; any other still declines. The
// preprocessor binds every constructor call, so a keyword reaching here is
// one of the constructor's parameters, given once.
static bool has_only_dtype_or_endpoint_keywords(const nlohmann::json &call_node)
{
  const auto &keywords = call_node.value("keywords", nlohmann::json::array());
  return std::all_of(
    keywords.begin(), keywords.end(), [](const nlohmann::json &kw) {
      const std::string arg = kw.value("arg", std::string());
      return arg == "dtype" || arg == "endpoint";
    });
}

// The structural/receiver checks materialize_numpy_constructor_array() needs
// before it can even ask which constructor it's looking at, split out so
// that function's own decision count stays small.
static bool is_recognized_numpy_constructor_call_shape(
  const nlohmann::json &call_node,
  const nlohmann::json &ast_json)
{
  if (
    !call_node.is_object() ||
    call_node.value("_type", std::string()) != "Call" ||
    !call_node.contains("func") || !call_node["func"].is_object() ||
    call_node["func"].value("_type", std::string()) != "Attribute" ||
    !call_node["func"].contains("attr") ||
    !call_node["func"].contains("value") ||
    !call_node["func"]["value"].is_object() ||
    call_node["func"]["value"].value("_type", std::string()) != "Name" ||
    !is_imported_numpy_module_alias(
      ast_json, call_node["func"]["value"].value("id", std::string())))
    return false;

  if (!has_only_dtype_or_endpoint_keywords(call_node))
    return false;

  return call_node.contains("args") && call_node["args"].is_array();
}

static std::optional<nlohmann::json> materialize_numpy_constructor_array(
  const nlohmann::json &call_node,
  const nlohmann::json &ast_json)
{
  if (!is_recognized_numpy_constructor_call_shape(call_node, ast_json))
    return std::nullopt;

  const std::string ctor = call_node["func"]["attr"].get<std::string>();
  const auto &args = call_node["args"];

  std::optional<nlohmann::json> materialized;
  if (ctor == "array")
    materialized = materialize_array(args);
  else if (ctor == "zeros" || ctor == "ones")
    materialized = materialize_zeros_ones(ctor, args);
  else if (ctor == "full")
    materialized = materialize_full(args);
  else if (ctor == "eye" || ctor == "identity")
    materialized = materialize_eye_identity(ctor, args);
  else if (ctor == "linspace")
    materialized = materialize_linspace(args, linspace_endpoint(call_node));
  else if (ctor == "arange")
    return materialize_arange_dtype(
      args, constructor_dtype_name(call_node, ast_json));

  if (!materialized)
    return std::nullopt;

  // dtype= normalizes/validates and casts every element the same way the
  // top-level `x = np.<ctor>(..., dtype=...)` assignment path already does
  // (cast_numpy_literal_to_dtype/get_dtype()), so a materialized re-reading
  // of this constructor call agrees with what actually got assigned --
  // explicitly rejecting object/complex/non-literal dtype rather than
  // silently misreading it (ADR-NP principle 3).
  for (const auto &kw : call_node.value("keywords", nlohmann::json::array()))
  {
    if (kw.value("arg", std::string()) != "dtype")
      continue;
    const std::string dtype = extract_numpy_dtype_name(kw["value"], ast_json);
    if (ctor == "linspace")
      return cast_numpy_linspace_literal_to_dtype(*materialized, dtype);
    return cast_numpy_literal_to_dtype(*materialized, dtype);
  }

  return materialized;
}

// True when call_node's attribute name is one materialize_numpy_constructor_
// array() knows about, regardless of whether materialization actually
// succeeded. Callers use this to tell "not a constructor call at all" (safe
// to fall back to args[0] for the pre-existing np.array(<literal>) shape)
// apart from "a recognized constructor call materialization declined on"
// (e.g. a dtype= keyword, a non-constant fill) -- the latter must not fall
// back to args[0] either, since that is exactly the shape/size argument
// this whole helper exists to stop misreading as array data.
static bool is_numpy_constructor_call_by_name(const nlohmann::json &call_node)
{
  if (
    !call_node.is_object() ||
    call_node.value("_type", std::string()) != "Call" ||
    !call_node.contains("func") || !call_node["func"].is_object() ||
    call_node["func"].value("_type", std::string()) != "Attribute" ||
    !call_node["func"].contains("attr"))
    return false;

  static const std::set<std::string> constructors = {
    "zeros", "ones", "full", "eye", "identity", "linspace", "arange"};
  return constructors.count(call_node["func"]["attr"].get<std::string>()) != 0;
}

// resolve_var()/resolve_numpy_var() copies only resolve a Name argument to
// its declaration; a constructor call passed inline as the argument itself
// (e.g. the arange(4) in np.sum(np.arange(4))) is left untouched and fails
// downstream extraction. Materializes it in place when possible, after the
// Name-resolution attempt above has already run (a no-op for an already
// materialized/non-Call node).
static void materialize_inline_numpy_constructor_call(
  nlohmann::json &node,
  const nlohmann::json &ast_json)
{
  if (!node.is_object() || node.value("_type", std::string()) != "Call")
    return;
  if (
    std::optional<nlohmann::json> materialized =
      materialize_numpy_constructor_array(node, ast_json))
    node = std::move(*materialized);
}

// True when call_node is a call to one of the comparison/logical functions
// the block below evaluates. Shared by the top-level dispatch and by
// resolve_numpy_logical_arg() below, so a call chained as another numpy
// call's argument is recognized the same way as a top-level call.
static bool is_numpy_logical_comparison_call(
  const nlohmann::json &call_node,
  const nlohmann::json &ast_json)
{
  if (
    !call_node.is_object() ||
    call_node.value("_type", std::string()) != "Call" ||
    !call_node.contains("func") || !call_node["func"].is_object() ||
    call_node["func"].value("_type", std::string()) != "Attribute" ||
    !call_node["func"].contains("attr") ||
    !call_node["func"].contains("value") ||
    !call_node["func"]["value"].is_object() ||
    call_node["func"]["value"].value("_type", std::string()) != "Name" ||
    !is_imported_numpy_module_alias(
      ast_json, call_node["func"]["value"].value("id", std::string())))
    return false;

  static const std::set<std::string> functions = {
    "greater",
    "less",
    "greater_equal",
    "less_equal",
    "equal",
    "not_equal",
    "logical_and",
    "logical_or",
    "logical_not",
    "where"};
  return functions.count(call_node["func"]["attr"].get<std::string>()) != 0;
}

static nlohmann::json make_bool_constant_node(bool value)
{
  nlohmann::json out;
  out["_type"] = "Constant";
  out["value"] = value;
  return out;
}

static nlohmann::json make_list_node(const std::vector<nlohmann::json> &elts)
{
  nlohmann::json out;
  out["_type"] = "List";
  out["elts"] = elts;
  return out;
}

// A node that reaches here unresolved (e.g. resolve_numpy_logical_arg left a
// recognized-but-not-evaluable chained call untouched) must raise, not
// silently stand in as false/0.0 -- the latter is exactly the class of
// silent-wrong-verdict bug this whole chaining fix exists to close.
static bool numpy_logical_as_bool(const nlohmann::json &node)
{
  numeric_value value;
  if (try_extract_numeric_constant(node, value))
    return to_double(value) != 0.0;
  if (node.is_object() && node.contains("value") && node["value"].is_boolean())
    return node["value"].get<bool>();
  throw std::runtime_error(
    "TypeError: numpy call composition could not resolve an operand to a "
    "constant value");
}

static double numpy_logical_as_double(const nlohmann::json &node)
{
  numeric_value value;
  if (try_extract_numeric_constant(node, value))
    return to_double(value);
  throw std::runtime_error(
    "TypeError: numpy call composition could not resolve an operand to a "
    "constant value");
}

static nlohmann::json numpy_compare_scalar(
  const std::string &op,
  const nlohmann::json &lhs,
  const nlohmann::json &rhs)
{
  const double left = numpy_logical_as_double(lhs);
  const double right = numpy_logical_as_double(rhs);
  bool result = false;
  if (op == "greater")
    result = left > right;
  else if (op == "less")
    result = left < right;
  else if (op == "greater_equal")
    result = left >= right;
  else if (op == "less_equal")
    result = left <= right;
  else if (op == "equal")
    result = left == right;
  else
    result = left != right;
  return make_bool_constant_node(result);
}

// Applies element_fn pairwise across lhs/rhs, broadcasting a scalar against a
// list on either side. Shared by comparisons and logical_and/or, both at the
// top-level dispatch and when evaluating a chained call. When both operands
// are lists, their lengths must agree -- indexing the shorter one past its
// end is an out-of-bounds JSON access, not a controlled diagnostic.
template <typename ElementFn>
static nlohmann::json numpy_broadcast_binary(
  const nlohmann::json &lhs,
  const nlohmann::json &rhs,
  ElementFn element_fn)
{
  const bool lhs_is_list = lhs.contains("elts") && lhs["elts"].is_array();
  const bool rhs_is_list = rhs.contains("elts") && rhs["elts"].is_array();

  if (lhs_is_list && rhs_is_list && lhs["elts"].size() != rhs["elts"].size())
    throw std::runtime_error(
      "TypeError: numpy comparison/logical operands have mismatched "
      "lengths");

  if (lhs_is_list)
  {
    std::vector<nlohmann::json> out_elts;
    for (std::size_t i = 0; i < lhs["elts"].size(); ++i)
    {
      const nlohmann::json &rhs_item = rhs_is_list ? rhs["elts"][i] : rhs;
      out_elts.push_back(element_fn(lhs["elts"][i], rhs_item));
    }
    return make_list_node(out_elts);
  }
  if (rhs_is_list)
  {
    std::vector<nlohmann::json> out_elts;
    for (const auto &rhs_item : rhs["elts"])
      out_elts.push_back(element_fn(lhs, rhs_item));
    return make_list_node(out_elts);
  }
  return element_fn(lhs, rhs);
}

// Bounds recursion for evaluate_numpy_logical_call() below. A handful of
// levels comfortably covers realistic chaining; beyond that, resolve_
// numpy_logical_arg() raises an explicit diagnostic instead of leaving an
// unresolved Call node for the caller's numeric/list extraction to silently
// misread (the exact failure mode this fix closes).
static constexpr int max_numpy_logical_chain_depth = 4;

// Single owner of the chaining-depth diagnostic (regex-pinned by
// regression/numpy/chaining_depth_exceeded_fail) so recursing one level
// deeper than the supported bound always reports the same, correct reason --
// resolve_numpy_logical_arg() is the only place that actually recurses, so
// it is the only call site that can legitimately hit this.
static void check_numpy_logical_chain_depth(int next_depth)
{
  if (next_depth > max_numpy_logical_chain_depth)
    throw std::runtime_error(
      "TypeError: numpy call composition exceeds the supported chaining "
      "depth");
}

static std::optional<nlohmann::json> evaluate_numpy_logical_call(
  const nlohmann::json &call_node,
  python_converter &converter,
  int depth);

// Resolves one argument of a numpy comparison/logical call: a Name is
// followed to its declaration; a Call to a recognized constructor is
// materialized; a Call to another comparison/logical function is evaluated
// recursively via evaluate_numpy_logical_call(), or left unresolved if that
// recognized call shape still isn't evaluable (e.g. a wrong argument count)
// rather than being misreported as a chaining-depth failure. Anything else
// (a function parameter, a call to an unrelated numpy function) is also left
// unchanged, so the caller's own numeric/list extraction raises an explicit
// TypeError on it exactly as it already does for any other unresolvable
// operand (see numpy_logical_as_bool/_double).
static nlohmann::json resolve_numpy_logical_arg(
  nlohmann::json arg,
  python_converter &converter,
  int depth)
{
  if (arg.is_object() && arg.value("_type", std::string()) == "Name")
  {
    // find_var_decl() below returns the first textual assignment to this
    // name, not the one that actually reaches this use site. A reassigned
    // name is left unresolved rather than risk reading a stale value.
    const std::string &name = arg["id"].get<std::string>();
    if (!json_utils::has_multiple_assignments_in_scope(
          name, converter.current_function_name(), converter.ast()))
    {
      const nlohmann::json decl = json_utils::find_var_decl(
        name, converter.current_function_name(), converter.ast());
      if (decl.contains("value") && decl["value"].is_object())
        arg = decl["value"];
    }
  }
  if (arg.is_object() && arg.value("_type", std::string()) == "Call")
  {
    if (
      std::optional<nlohmann::json> materialized =
        materialize_numpy_constructor_array(arg, converter.ast()))
      return *materialized;
    if (is_numpy_logical_comparison_call(arg, converter.ast()))
    {
      check_numpy_logical_chain_depth(depth + 1);
      if (
        std::optional<nlohmann::json> evaluated =
          evaluate_numpy_logical_call(arg, converter, depth + 1))
        return *evaluated;
    }
  }
  return arg;
}

static std::optional<nlohmann::json> evaluate_numpy_compare_call(
  const std::string &function,
  const nlohmann::json &args,
  python_converter &converter,
  int depth)
{
  if (args.size() != 2)
    return std::nullopt;
  const nlohmann::json lhs =
    resolve_numpy_logical_arg(args[0], converter, depth);
  const nlohmann::json rhs =
    resolve_numpy_logical_arg(args[1], converter, depth);
  return numpy_broadcast_binary(
    lhs, rhs, [&](const nlohmann::json &a, const nlohmann::json &b) {
      return numpy_compare_scalar(function, a, b);
    });
}

static std::optional<nlohmann::json> evaluate_numpy_logical_and_or_call(
  const std::string &function,
  const nlohmann::json &args,
  python_converter &converter,
  int depth)
{
  if (args.size() != 2)
    return std::nullopt;
  const nlohmann::json lhs =
    resolve_numpy_logical_arg(args[0], converter, depth);
  const nlohmann::json rhs =
    resolve_numpy_logical_arg(args[1], converter, depth);
  return numpy_broadcast_binary(
    lhs, rhs, [&](const nlohmann::json &a, const nlohmann::json &b) {
      const bool l = numpy_logical_as_bool(a);
      const bool r = numpy_logical_as_bool(b);
      return make_bool_constant_node(
        function == "logical_and" ? (l && r) : (l || r));
    });
}

static std::optional<nlohmann::json> evaluate_numpy_logical_not_call(
  const nlohmann::json &args,
  python_converter &converter,
  int depth)
{
  if (args.size() != 1)
    return std::nullopt;
  const nlohmann::json arg =
    resolve_numpy_logical_arg(args[0], converter, depth);
  if (arg.contains("elts") && arg["elts"].is_array())
  {
    std::vector<nlohmann::json> out_elts;
    for (const auto &item : arg["elts"])
      out_elts.push_back(make_bool_constant_node(!numpy_logical_as_bool(item)));
    return make_list_node(out_elts);
  }
  return make_bool_constant_node(!numpy_logical_as_bool(arg));
}

// Shared by evaluate_numpy_where_call() below and the top-level "where"
// dispatch, so the length validation lives in exactly one place. When x or y
// is a list, it must have the same length as cond -- indexing a shorter one
// past its end is an out-of-bounds JSON access, not a controlled diagnostic.
static nlohmann::json numpy_where_select(
  const nlohmann::json &cond,
  const nlohmann::json &x,
  const nlohmann::json &y)
{
  if (!cond.contains("elts") || !cond["elts"].is_array())
    return numpy_logical_as_bool(cond) ? x : y;

  const bool x_is_list = x.contains("elts") && x["elts"].is_array();
  const bool y_is_list = y.contains("elts") && y["elts"].is_array();
  const std::size_t n = cond["elts"].size();
  if (
    (x_is_list && x["elts"].size() != n) ||
    (y_is_list && y["elts"].size() != n))
    throw std::runtime_error(
      "TypeError: numpy.where() operands have mismatched lengths");

  std::vector<nlohmann::json> out_elts;
  for (std::size_t i = 0; i < n; ++i)
  {
    const bool choose_x = numpy_logical_as_bool(cond["elts"][i]);
    out_elts.push_back(
      choose_x ? (x_is_list ? x["elts"][i] : x)
               : (y_is_list ? y["elts"][i] : y));
  }
  return make_list_node(out_elts);
}

static std::optional<nlohmann::json> evaluate_numpy_where_call(
  const nlohmann::json &args,
  python_converter &converter,
  int depth)
{
  if (args.size() != 3)
    return std::nullopt;
  const nlohmann::json cond =
    resolve_numpy_logical_arg(args[0], converter, depth);
  const nlohmann::json x = resolve_numpy_logical_arg(args[1], converter, depth);
  const nlohmann::json y = resolve_numpy_logical_arg(args[2], converter, depth);
  return numpy_where_select(cond, x, y);
}

// Evaluates a numpy comparison/logical Call node to its literal JSON result
// (a "List" of booleans/values, or a scalar "Constant"), so it can resolve a
// call chained as another numpy call's argument -- either nested directly
// (np.logical_not(np.equal(a, b))) or via an intermediate variable
// (x = np.equal(a, b); np.logical_not(x)). Mirrors the top-level dispatch in
// numpy_call_expr::get() for these same functions; both share the helpers
// above instead of each reimplementing broadcasting/comparison logic. Every
// caller already checks the chaining depth before reaching here (see
// check_numpy_logical_chain_depth()), so this only re-validates the call
// shape itself.
static std::optional<nlohmann::json> evaluate_numpy_logical_call(
  const nlohmann::json &call_node,
  python_converter &converter,
  int depth)
{
  if (!is_numpy_logical_comparison_call(call_node, converter.ast()))
    return std::nullopt;

  const std::string function = call_node["func"]["attr"].get<std::string>();
  const auto &args = call_node["args"];

  if (
    function == "greater" || function == "less" ||
    function == "greater_equal" || function == "less_equal" ||
    function == "equal" || function == "not_equal")
    return evaluate_numpy_compare_call(function, args, converter, depth);

  if (function == "logical_and" || function == "logical_or")
    return evaluate_numpy_logical_and_or_call(function, args, converter, depth);

  if (function == "logical_not")
    return evaluate_numpy_logical_not_call(args, converter, depth);

  if (function == "where")
    return evaluate_numpy_where_call(args, converter, depth);

  return std::nullopt;
}

// full()/eye()/identity()/linspace() are declared through to_list_expr in
// the real creation path (see array_creation_funcs and its neighbours),
// which forces a dynamic PyListObj representation instead of a plain
// array. zeros()/ones()/np.array(<literal>) use a plain array. A runtime
// backend call that takes the address of the argument (e.g. transpose's
// array path) assumes a flat array's memory layout, which does not match
// a PyListObj's layout and reads out of bounds. Callers must route the
// former group through a compile-time literal fold instead (see
// try_fold_transpose_literal_2d).
static bool
is_dynamic_list_backed_numpy_constructor(const nlohmann::json &call_node)
{
  if (
    !call_node.is_object() ||
    call_node.value("_type", std::string()) != "Call" ||
    !call_node.contains("func") || !call_node["func"].is_object() ||
    call_node["func"].value("_type", std::string()) != "Attribute" ||
    !call_node["func"].contains("attr"))
    return false;

  static const std::set<std::string> dynamic_list_ctors = {
    "full", "eye", "identity", "linspace"};
  return dynamic_list_ctors.count(
           call_node["func"]["attr"].get<std::string>()) != 0;
}

static bool numeric_2d_list_is_rectangular(
  const nlohmann::json &elts,
  std::size_t col_count)
{
  for (const auto &row : elts)
  {
    if (
      !row.is_object() || row.value("_type", std::string()) != "List" ||
      !row.contains("elts") || row["elts"].size() != col_count)
      return false;
  }
  return true;
}

static std::optional<nlohmann::json> build_transposed_literal(
  const nlohmann::json &elts,
  std::size_t row_count,
  std::size_t col_count)
{
  nlohmann::json transposed;
  transposed["_type"] = "List";
  transposed["elts"] = nlohmann::json::array();
  for (std::size_t c = 0; c < col_count; ++c)
  {
    nlohmann::json out_row;
    out_row["_type"] = "List";
    out_row["elts"] = nlohmann::json::array();
    for (std::size_t r = 0; r < row_count; ++r)
    {
      numeric_value value;
      if (!try_extract_numeric_constant(elts[r]["elts"][c], value))
        return std::nullopt;
      out_row["elts"].push_back(build_constant_node(value));
    }
    transposed["elts"].push_back(out_row);
  }
  return transposed;
}

// Computes np.transpose() directly over a fully-materialized numeric
// literal (all Constant leaves), returning nullopt for anything this
// conservative fold does not model (non-rectangular, 3D+, non-numeric
// elements). A 1D literal is returned unchanged (transpose of a 1D array
// is itself).
static std::optional<exprt> try_fold_transpose_literal_2d(
  const nlohmann::json &list_arg,
  python_converter &converter)
{
  if (
    !list_arg.is_object() || list_arg.value("_type", std::string()) != "List" ||
    !list_arg.contains("elts") || !list_arg["elts"].is_array())
    return std::nullopt;

  const auto &elts = list_arg["elts"];
  const bool is_1d =
    elts.empty() ||
    !(elts[0].is_object() && elts[0].value("_type", std::string()) == "List");

  // current_lhs is private to python_converter; the caller (a friend of
  // python_converter, unlike this free function) is responsible for
  // updating it with the returned expression's type.
  if (is_1d)
    return converter.get_expr(list_arg);

  const std::size_t row_count = elts.size();
  const std::size_t col_count =
    elts[0].contains("elts") ? elts[0]["elts"].size() : 0;
  if (col_count == 0 || !numeric_2d_list_is_rectangular(elts, col_count))
    return std::nullopt;

  std::optional<nlohmann::json> transposed =
    build_transposed_literal(elts, row_count, col_count);
  if (!transposed)
    return std::nullopt;

  return converter.get_expr(*transposed);
}

static nlohmann::json unwrap_list_like_node(const nlohmann::json &node)
{
  if (!node.is_object() || !node.contains("_type"))
    return {};

  if (node["_type"] == "List")
    return node;

  if (
    node.contains("value") && node["value"].is_object() &&
    node["value"].contains("_type"))
  {
    auto nested = unwrap_list_like_node(node["value"]);
    if (!nested.is_null() && nested.is_object())
      return nested;
  }

  return {};
}

numpy_call_expr::numpy_call_expr(
  const symbol_id &function_id,
  const nlohmann::json &call,
  python_converter &converter)
  : function_call_expr(function_id, call, converter),
    outer_build_static_lists_(converter.build_static_lists)
{
  converter_.build_static_lists = true;
}

numpy_call_expr::~numpy_call_expr()
{
  converter_.build_static_lists = outer_build_static_lists_;
}

const nlohmann::json *
numpy_call_expr::find_keyword_arg(const std::string &name) const
{
  if (!call_.contains("keywords"))
    return nullptr;
  for (const auto &kw : call_["keywords"])
    if (kw["_type"] == "keyword" && !kw["arg"].is_null() && kw["arg"] == name)
      return &kw["value"];
  return nullptr;
}

void numpy_call_expr::reject_invalid_eye_identity_args(
  const std::string &function) const
{
  const nlohmann::json *m_keyword =
    function == "eye" ? find_keyword_arg("M") : nullptr;
  if (
    call_["args"].empty() || call_["args"].size() > 2 ||
    (function == "identity" && m_keyword) ||
    (m_keyword && call_["args"].size() > 1))
    throw std::runtime_error(
      "TypeError: numpy.eye()/identity() expects 1 or 2 arguments");
}

nlohmann::json numpy_call_expr::eye_column_arg_or_default(
  const std::string &function,
  const nlohmann::json &default_arg) const
{
  if (function != "eye")
    return default_arg;

  if (call_["args"].size() > 1)
    return call_["args"][1];

  if (const nlohmann::json *m_keyword = find_keyword_arg("M"))
    return *m_keyword;

  return default_arg;
}

long long
numpy_call_expr::extract_literal_diagonal_offset(const char *error_context)
{
  long long offset = 0;
  const nlohmann::json *offset_node =
    call_["args"].size() > 1 ? &call_["args"][1] : find_keyword_arg("offset");
  if (!offset_node)
    return offset;

  numeric_value offset_value;
  if (
    !try_extract_numeric_constant(*offset_node, offset_value) ||
    !offset_value.is_int)
    throw std::runtime_error(
      std::string("TypeError: numpy ") + error_context +
      " requires a literal offset");
  return offset_value.int_value;
}

static std::optional<nlohmann::json>
materialize_literal_diagonal(const nlohmann::json &array_node, long long offset)
{
  std::vector<std::size_t> shape;
  if (!get_literal_shape(array_node, shape) || shape.size() != 2)
    return std::nullopt;

  long long row = offset < 0 ? -offset : 0;
  long long col = offset > 0 ? offset : 0;
  const long long rows = static_cast<long long>(shape[0]);
  const long long cols = static_cast<long long>(shape[1]);

  nlohmann::json result;
  result["_type"] = "List";
  result["elts"] = nlohmann::json::array();
  while (row < rows && col < cols)
  {
    result["elts"].push_back(array_node["elts"][row]["elts"][col]);
    ++row;
    ++col;
  }
  return result;
}

exprt numpy_call_expr::handle_diagonal_call()
{
  if (call_["args"].empty())
    throw std::runtime_error(
      "TypeError: numpy.diagonal() requires an array argument");

  // NumPy's diagonal(a, offset=0, axis1=0, axis2=1) supports arbitrary
  // axis1/axis2 for arrays with more than 2 dimensions; this ADR is
  // 2-D-only, so anything other than the default pair is out of scope.
  // axis1/axis2 are the 3rd/4th positional parameters, so a caller can
  // pass them positionally instead of by keyword.
  if (
    call_["args"].size() > 2 || find_keyword_arg("axis1") ||
    find_keyword_arg("axis2"))
    throw std::runtime_error(
      "TypeError: numpy diagonal only supports the default axis1/axis2");

  long long offset = extract_literal_diagonal_offset("diagonal");

  std::optional<nlohmann::json> materialized =
    get_literal_numpy_array_arg(call_["args"][0]);
  if (!materialized)
    materialized =
      materialize_numpy_constructor_array(call_["args"][0], converter_.ast());
  if (materialized)
  {
    if (
      std::optional<nlohmann::json> diagonal =
        materialize_literal_diagonal(*materialized, offset))
    {
      const bool old_build_static_lists = converter_.build_static_lists;
      converter_.build_static_lists = false;
      exprt result = converter_.get_expr(*diagonal);
      converter_.build_static_lists = old_build_static_lists;
      return result;
    }
  }

  exprt array_expr = converter_.get_expr(call_["args"][0]);
  python_list list(converter_, call_);
  if (
    std::optional<exprt> view =
      list.try_build_diagonal_pointer_view(array_expr, offset))
    return *view;

  throw std::runtime_error(
    "TypeError: numpy.diagonal() is only supported when assigned "
    "directly to a variable");
}

exprt numpy_call_expr::handle_trace_call()
{
  if (call_["args"].empty())
    throw std::runtime_error(
      "TypeError: numpy.trace() requires an array argument");

  // Same 2-D-only scope as np.diagonal: axis1/axis2 are trace's 3rd/4th
  // positional parameters (trace(a, offset=0, axis1=0, axis2=1, dtype=None,
  // out=None)), so passing axis1 alone already means a 3rd positional arg
  // (size() > 2), one before dtype/out's own threshold below.
  if (
    call_["args"].size() > 2 || find_keyword_arg("axis1") ||
    find_keyword_arg("axis2"))
    throw std::runtime_error(
      "TypeError: numpy trace only supports the default axis1/axis2");

  // Any positional dtype/out is already excluded by the axis1/axis2 check
  // above (dtype/out sit two positions further out), so only their keyword
  // forms need checking here.
  if (find_keyword_arg("dtype") || find_keyword_arg("out"))
    throw std::runtime_error(
      "TypeError: numpy trace does not support out/dtype");

  long long offset = extract_literal_diagonal_offset("trace");

  exprt array_expr = converter_.get_expr(call_["args"][0]);
  python_list list(converter_, call_);
  if (std::optional<exprt> sum = list.build_trace_reduction(array_expr, offset))
    return *sum;

  throw std::runtime_error("TypeError: numpy.trace() requires a 2-D array");
}

exprt numpy_call_expr::handle_fill_diagonal_call()
{
  if (call_["args"].size() < 2)
    throw std::runtime_error(
      "TypeError: numpy.fill_diagonal() requires an array and a value "
      "argument");

  if (call_["args"].size() > 2 || find_keyword_arg("wrap"))
    throw std::runtime_error(
      "TypeError: numpy fill_diagonal does not support wrap");

  exprt array_expr = converter_.get_expr(call_["args"][0]);
  python_list list(converter_, call_);
  if (!list.try_build_fill_diagonal_mutation(array_expr, call_["args"][1]))
    throw std::runtime_error(
      "TypeError: numpy fill_diagonal requires a 2-D array");

  return exprt();
}

std::optional<exprt> numpy_call_expr::handle_ravel_pointer_view_attempt()
{
  if (function_id_.get_function() != "ravel" || call_["args"].empty())
    return std::nullopt;

  // np.ravel(a, order='C') (the default) flattens row-major and aliases a's
  // own buffer; any other order (e.g. 'F') flattens column-major and is a
  // copy in real NumPy (confirmed against NumPy 2.5.2), not this same
  // pointer view. order= is ravel's only other parameter, so a 2nd
  // positional argument or an order= keyword at all -- regardless of its
  // literal value -- means declining here and falling through to the
  // existing copy-based ravel/flatten/nditer handling below.
  if (call_["args"].size() > 1 || find_keyword_arg("order"))
    return std::nullopt;

  exprt array_expr = converter_.get_expr(call_["args"][0]);
  python_list ravel_view_list(converter_, call_);
  return ravel_view_list.try_build_ravel_pointer_view(array_expr);
}

std::optional<exprt> numpy_call_expr::try_get_pointer_view_call_result()
{
  const std::string &function = function_id_.get_function();
  if (function == "diagonal")
    return handle_diagonal_call();
  if (function == "trace")
    return handle_trace_call();
  if (function == "fill_diagonal")
    return handle_fill_diagonal_call();
  return std::nullopt;
}

static typet get_nested_array_element_type(typet type)
{
  while (type.is_array())
    type = type.subtype();
  return type;
}

static typet build_nested_array_type(
  const type_handler &type_handler,
  const typet &element_type,
  const std::vector<int> &shape,
  std::size_t depth = 0)
{
  if (depth == shape.size())
    return element_type;
  typet subtype =
    build_nested_array_type(type_handler, element_type, shape, depth + 1);
  return type_handler.build_array(subtype, shape[depth]);
}

static exprt index_nested_array_expr(
  const exprt &source_expr,
  const std::vector<exprt> &indices)
{
  exprt current = source_expr;
  for (const exprt &index : indices)
    current = np_index(current, index, current.type().subtype());
  return current;
}

static exprt build_numpy_axis_permuted_expr_rec(
  const type_handler &type_handler,
  const exprt &source_expr,
  const std::vector<int> &source_shape,
  const std::vector<std::size_t> &axes,
  const typet &result_type,
  std::vector<exprt> &output_indices,
  std::size_t depth)
{
  if (depth == axes.size())
  {
    std::vector<exprt> source_indices(axes.size());
    for (std::size_t i = 0; i < axes.size(); ++i)
      source_indices[axes[i]] = output_indices[i];
    return index_nested_array_expr(source_expr, source_indices);
  }

  exprt result = gen_zero(result_type);
  result.operands().clear();
  for (int i = 0; i < source_shape[axes[depth]]; ++i)
  {
    output_indices.push_back(from_integer(i, size_type()));
    result.operands().push_back(build_numpy_axis_permuted_expr_rec(
      type_handler,
      source_expr,
      source_shape,
      axes,
      result_type.subtype(),
      output_indices,
      depth + 1));
    output_indices.pop_back();
  }
  return result;
}

static std::vector<std::size_t> reversed_numpy_axes(std::size_t rank)
{
  std::vector<std::size_t> axes(rank);
  std::iota(axes.begin(), axes.end(), 0);
  std::reverse(axes.begin(), axes.end());
  return axes;
}

static exprt build_numpy_axis_permuted_expr(
  const type_handler &type_handler,
  const exprt &source_expr,
  const std::vector<int> &source_shape,
  const std::vector<std::size_t> &axes)
{
  std::vector<int> result_shape;
  result_shape.reserve(axes.size());
  for (std::size_t axis : axes)
    result_shape.push_back(source_shape[axis]);

  typet result_type = build_nested_array_type(
    type_handler,
    get_nested_array_element_type(source_expr.type()),
    result_shape);

  std::vector<exprt> output_indices;
  return build_numpy_axis_permuted_expr_rec(
    type_handler,
    source_expr,
    source_shape,
    axes,
    result_type,
    output_indices,
    0);
}

static exprt build_numpy_axis_swapped_2d_expr(
  const type_handler &type_handler,
  const exprt &source_expr,
  const std::vector<int> &source_shape)
{
  return build_numpy_axis_permuted_expr(
    type_handler, source_expr, source_shape, {1, 0});
}

exprt numpy_call_expr::handle_axis_permutation_view_call(
  const std::string &function)
{
  if (call_["args"].size() < 3)
    throw std::runtime_error(
      "TypeError: numpy." + function + "() requires array and axis arguments");

  exprt source_expr = converter_.get_expr(call_["args"][0]);
  std::vector<int> source_shape =
    type_handler_.get_array_type_shape(source_expr.type());
  if (source_shape.empty())
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() currently supports only fixed-shape arrays");

  const std::size_t rank = source_shape.size();
  std::array<long long, 2> axis_values{};
  for (std::size_t i = 0; i < axis_values.size(); ++i)
  {
    numeric_value axis_value;
    if (
      !try_extract_numeric_constant(call_["args"][i + 1], axis_value) ||
      !axis_value.is_int)
      throw std::runtime_error(
        "TypeError: numpy." + function + "() axis must be a concrete integer");

    long long axis = axis_value.int_value;
    if (axis < 0)
      axis += static_cast<long long>(rank);
    if (axis < 0 || axis >= static_cast<long long>(rank))
      throw std::runtime_error(
        "AxisError: axis " + std::to_string(axis_value.int_value) +
        " is out of bounds for array of dimension " + std::to_string(rank));
    axis_values[i] = axis;
  }

  if (axis_values[0] == axis_values[1])
  {
    if (converter_.current_lhs)
    {
      converter_.current_lhs->type() = source_expr.type();
      converter_.update_symbol(*converter_.current_lhs);
    }
    return source_expr;
  }

  std::vector<std::size_t> axes(rank);
  std::iota(axes.begin(), axes.end(), 0);
  if (function == "swapaxes")
  {
    std::swap(
      axes[static_cast<std::size_t>(axis_values[0])],
      axes[static_cast<std::size_t>(axis_values[1])]);
  }
  else
  {
    std::size_t source_axis = static_cast<std::size_t>(axis_values[0]);
    std::size_t destination = static_cast<std::size_t>(axis_values[1]);
    std::size_t moved_axis = axes[source_axis];
    axes.erase(axes.begin() + source_axis);
    axes.insert(axes.begin() + destination, moved_axis);
  }

  exprt transposed = build_numpy_axis_permuted_expr(
    type_handler_, source_expr, source_shape, axes);
  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = transposed.type();
    converter_.update_symbol(*converter_.current_lhs);
  }
  return transposed;
}

exprt numpy_call_expr::handle_broadcast_to_call()
{
  if (call_["args"].size() < 2)
    throw std::runtime_error(
      "TypeError: numpy.broadcast_to() requires array and shape arguments");

  nlohmann::json arr_arg = call_["args"][0];
  if (arr_arg.contains("_type") && arr_arg["_type"] == "Name")
  {
    const std::string name = arr_arg["id"].get<std::string>();
    if (
      json_utils::has_multiple_assignments_in_scope(
        name, converter_.current_function_name(), converter_.ast()))
      throw std::runtime_error(
        "TypeError: numpy.broadcast_to() currently supports only "
        "single-assignment array inputs");

    arr_arg = json_utils::find_var_decl(
      arr_arg["id"], converter_.current_function_name(), converter_.ast());
    if (arr_arg.contains("value") && arr_arg["value"].is_object())
      arr_arg = arr_arg["value"];
  }
  if (
    std::optional<nlohmann::json> literal_arg =
      get_literal_numpy_array_arg(arr_arg))
    arr_arg = std::move(*literal_arg);

  std::vector<std::size_t> source_shape;
  if (!get_literal_shape(arr_arg, source_shape))
    throw std::runtime_error(
      "TypeError: numpy.broadcast_to() currently supports only constant "
      "arrays");

  std::optional<std::vector<std::size_t>> target_shape =
    parse_numpy_literal_shape_arg(call_["args"][1]);
  if (!target_shape)
    throw std::runtime_error(
      "TypeError: numpy.broadcast_to() shape must contain concrete integers");

  if (target_shape->empty() || target_shape->size() > 2)
    throw std::runtime_error(
      "TypeError: numpy.broadcast_to() currently supports rank 1 or 2 shapes");

  std::vector<std::size_t> computed_shape;
  if (
    !compute_broadcast_shape(source_shape, *target_shape, computed_shape) ||
    computed_shape != *target_shape)
    throw std::runtime_error(
      "ValueError: operands could not be broadcast together with shapes " +
      format_shape(source_shape) + " " + format_shape(*target_shape));

  std::vector<std::size_t> indices;
  nlohmann::json result;
  if (!build_broadcast_to_literal_result(
        arr_arg, source_shape, *target_shape, indices, 0, result))
    throw std::runtime_error(
      "TypeError: numpy.broadcast_to() currently supports only constant "
      "arrays");

  return converter_.get_expr(result);
}

// The elements a bare np.nditer(...) yields. A view whose layout is only
// known at run time keeps the descriptor list it is iterated through.
exprt numpy_call_expr::get_nditer_list(const nlohmann::json &arg)
{
  if (!is_runtime_layout_view(arg))
    return numpy_nditer(converter_).as_list(call_);
  reject_unsupported_nditer_keywords(arg);
  if (
    std::optional<exprt> descriptor_list =
      try_build_nditer_descriptor_list(arg))
    return *descriptor_list;
  throw std::runtime_error(
    "TypeError: numpy.nditer() over this view is not supported");
}

// A named view whose extent or stride is only known at run time.
bool numpy_call_expr::is_runtime_layout_view(const nlohmann::json &arg) const
{
  if (arg.value("_type", "") != "Name")
    return false;
  const auto *info =
    converter_.find_numpy_pointer_view_info(arg["id"].get<std::string>());
  return info && info->is_symbolic();
}

std::optional<exprt>
numpy_call_expr::try_build_nditer_descriptor_list(const nlohmann::json &arg)
{
  if (
    std::optional<exprt> runtime_list =
      python_list(converter_, call_).try_build_symbolic_view_list(arg, false))
    return runtime_list;

  std::optional<std::vector<nlohmann::json>> logical_elements =
    converter_.build_numpy_nditer_logical_elements(arg);
  if (!logical_elements)
    return std::nullopt;

  std::vector<exprt> elems;
  elems.reserve(logical_elements->size());
  for (const nlohmann::json &elem : *logical_elements)
    elems.push_back(converter_.get_expr(elem));

  nlohmann::json list_node{
    {"_type", "List"}, {"elts", nlohmann::json::array()}};
  python_list list(converter_, list_node);
  return list.build_list_from_exprs(elems);
}

// One reshape dimension: an integer literal, possibly negated; INT64_MIN when
// the node is not a concrete integer.
static int64_t parse_reshape_dim(const nlohmann::json &node)
{
  if (!node.is_object())
    return INT64_MIN;
  if (
    node.value("_type", "") == "Constant" && node.contains("value") &&
    node["value"].is_number_integer())
    return node["value"].get<int64_t>();
  if (
    node.value("_type", "") == "UnaryOp" && node.contains("op") &&
    node["op"]["_type"] == "USub" && node.contains("operand") &&
    node["operand"]["_type"] == "Constant" &&
    node["operand"]["value"].is_number_integer())
    return -node["operand"]["value"].get<int64_t>();
  return INT64_MIN;
}

static int64_t require_reshape_dim(const nlohmann::json &node, const char *msg)
{
  const int64_t dim = parse_reshape_dim(node);
  if (dim == INT64_MIN)
    throw std::runtime_error(msg);
  return dim;
}

// The requested dimensions of a reshape call, as written (-1 included).
static std::vector<int64_t> raw_reshape_dims(const nlohmann::json &call)
{
  static const char *const not_concrete =
    "TypeError: numpy.reshape() shape must contain concrete integers";
  std::vector<int64_t> raw_shape;
  const auto &shape_arg = call["args"][1];
  if (
    shape_arg.is_object() &&
    (shape_arg.value("_type", "") == "Tuple" ||
     shape_arg.value("_type", "") == "List") &&
    shape_arg.contains("elts"))
  {
    for (const auto &e : shape_arg["elts"])
      raw_shape.push_back(require_reshape_dim(e, not_concrete));
    return raw_shape;
  }
  if (call["args"].size() > 2)
  {
    // Method form with each dimension as its own positional argument
    // (a.reshape(d1, d2, ...)). numpy.reshape(a, 2, 3) has no such form:
    // its third positional argument is `order`, so reject it rather than
    // reinterpret it as a split dimension.
    if (!call.value("_numpy_method_form", false))
      throw std::runtime_error(
        "TypeError: numpy.reshape() does not accept dimensions as "
        "separate positional arguments; pass a tuple, or use the "
        "a.reshape(d1, d2, ...) method form");
    for (std::size_t i = 1; i < call["args"].size(); ++i)
      raw_shape.push_back(require_reshape_dim(call["args"][i], not_concrete));
    return raw_shape;
  }
  raw_shape.push_back(require_reshape_dim(
    shape_arg,
    "TypeError: numpy.reshape() shape must be a concrete integer or tuple"));
  return raw_shape;
}

// Resolves a -1 entry against `total` (unknown for run-time extents) and
// checks the element count.
static std::vector<std::size_t> resolve_reshape_dims(
  const std::vector<int64_t> &raw_shape,
  std::optional<std::size_t> total)
{
  std::vector<std::size_t> new_shape;
  std::size_t inferred_idx = raw_shape.size();
  std::size_t known_product = 1;
  for (std::size_t i = 0; i < raw_shape.size(); ++i)
  {
    if (raw_shape[i] == -1 && inferred_idx != raw_shape.size())
      throw std::runtime_error(
        "ValueError: can only specify one unknown dimension");
    if (raw_shape[i] < -1)
      throw std::runtime_error(
        "ValueError: negative dimensions are not allowed");
    if (raw_shape[i] == -1)
      inferred_idx = i;
    new_shape.push_back(
      raw_shape[i] == -1 ? 0 : static_cast<std::size_t>(raw_shape[i]));
    if (raw_shape[i] != -1)
      known_product *= new_shape.back();
  }
  if (inferred_idx != raw_shape.size())
  {
    if (!total)
      throw std::runtime_error(
        "TypeError: numpy.reshape() cannot infer a -1 dimension for a view "
        "with run-time extents");
    if (known_product == 0 || *total % known_product != 0)
      throw std::runtime_error(
        "ValueError: cannot reshape array of size " + std::to_string(*total) +
        " into shape with remainder");
    new_shape[inferred_idx] = *total / known_product;
  }

  std::size_t new_total = 1;
  for (auto d : new_shape)
    new_total *= d;
  if (total && new_total != *total)
    throw std::runtime_error(
      "ValueError: cannot reshape array of size " + std::to_string(*total) +
      " into shape " + format_shape(new_shape));
  return new_shape;
}

std::vector<std::size_t>
numpy_call_expr::resolve_reshape_shape(std::optional<std::size_t> total) const
{
  return resolve_reshape_dims(raw_reshape_dims(call_), total);
}

// NumPy's _attempt_nocopy_reshape for C order (element strides): the strides
// of a view with `new_shape` over an array of `old_shape`/`old_strides`, or
// nullopt when the elements must be copied. Size-1 axes never constrain it.
static std::vector<long long>
row_major_element_strides(const std::vector<std::size_t> &shape)
{
  std::vector<long long> strides(shape.size(), 1);
  for (std::size_t k = shape.size(); k-- > 1;)
    strides[k - 1] = strides[k] * static_cast<long long>(shape[k]);
  return strides;
}

// Drops the size-1 axes of a shape/strides pair; false when an axis is empty.
static bool drop_unit_axes(
  const std::vector<long long> &old_shape,
  const std::vector<long long> &old_strides,
  std::vector<long long> &dims,
  std::vector<long long> &strides)
{
  for (std::size_t axis = 0; axis < old_shape.size(); ++axis)
  {
    if (old_shape[axis] == 0)
      return false;
    if (old_shape[axis] != 1)
    {
      dims.push_back(old_shape[axis]);
      strides.push_back(old_strides[axis]);
    }
  }
  return true;
}

static std::optional<std::vector<long long>> nocopy_reshape_strides(
  const std::vector<long long> &old_shape,
  const std::vector<long long> &old_strides,
  const std::vector<std::size_t> &new_shape)
{
  std::vector<long long> dims;
  std::vector<long long> strides;
  if (!drop_unit_axes(old_shape, old_strides, dims, strides))
    return row_major_element_strides(new_shape);

  const std::size_t old_rank = dims.size();
  const std::size_t new_rank = new_shape.size();
  std::vector<long long> new_strides(new_rank, 0);
  std::size_t oi = 0, oj = 1, ni = 0, nj = 1;
  while (ni < new_rank && oi < old_rank)
  {
    long long np = static_cast<long long>(new_shape[ni]);
    long long op = dims[oi];
    while (np != op)
    {
      if (np < op)
      {
        if (nj >= new_rank)
          return std::nullopt;
        np *= static_cast<long long>(new_shape[nj++]);
      }
      else
      {
        if (oj >= old_rank)
          return std::nullopt;
        op *= dims[oj++];
      }
    }
    for (std::size_t ok = oi; ok + 1 < oj; ++ok)
      if (strides[ok] != dims[ok + 1] * strides[ok + 1])
        return std::nullopt;
    new_strides[nj - 1] = strides[oj - 1];
    for (std::size_t nk = nj - 1; nk > ni; --nk)
      new_strides[nk - 1] =
        new_strides[nk] * static_cast<long long>(new_shape[nk]);
    ni = nj++;
    oi = oj++;
  }
  const long long last_stride = ni >= 1 ? new_strides[ni - 1] : 1;
  for (std::size_t nk = ni; nk < new_rank; ++nk)
    new_strides[nk] = last_stride;
  return new_strides;
}

std::optional<exprt> numpy_call_expr::reshape_strided_view(
  python_list &list,
  const python_list::strided_view_desc &strided,
  const nlohmann::json &arg,
  bool as_view) const
{
  if (axes_are_symbolic(strided.axes))
    return list.try_reshape_symbolic_view(
      arg, resolve_reshape_shape(std::nullopt));
  long long total = 1;
  std::vector<long long> old_shape;
  std::vector<long long> old_strides;
  for (const auto &axis : strided.axes)
  {
    total *= axis.extent;
    old_shape.push_back(axis.extent);
    old_strides.push_back(axis.stride);
  }
  const std::vector<std::size_t> new_shape =
    resolve_reshape_shape(static_cast<std::size_t>(total));
  // NumPy returns a view whenever the strides can be adjusted, a copy else.
  const std::optional<std::vector<long long>> strides =
    as_view ? nocopy_reshape_strides(old_shape, old_strides, new_shape)
            : std::nullopt;
  if (!strides)
    return list.copy_strided_view(
      strided, from_integer(0, size_type()), strided.axes, &new_shape);
  std::vector<python_list::strided_axis> axes(new_shape.size());
  for (std::size_t axis = 0; axis < axes.size(); ++axis)
  {
    axes[axis].extent = static_cast<long long>(new_shape[axis]);
    axes[axis].stride = (*strides)[axis];
  }
  return list.register_strided_view(
    strided, from_integer(0, size_type()), axes);
}

std::optional<exprt> numpy_call_expr::try_build_reshape_pointer_view()
{
  const nlohmann::json &arg = call_["args"][0];
  if (!arg.is_object() || arg.value("_type", "") != "Name")
    return std::nullopt;

  const std::string source_id =
    converter_.resolve_name_symbol_id(arg["id"].get<std::string>());
  if (
    source_id.empty() || converter_.numpy_array_symbols_.count(source_id) == 0)
    return std::nullopt;

  // The operand is not the assignment's bound value.
  exprt *lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  exprt array = converter_.get_expr(arg);
  converter_.current_lhs = lhs;

  python_list list(converter_, call_);
  const std::optional<flat_array_shape_info> source =
    list.flat_shape_info_of(array);
  if (!source)
  {
    // A non-contiguous view cannot always be reshaped in place.
    const std::optional<python_list::strided_view_desc> strided =
      list.describe_strided_view(array);
    if (!strided)
      return std::nullopt;
    return reshape_strided_view(list, *strided, arg, lhs && lhs->is_symbol());
  }

  const std::vector<std::size_t> shape =
    resolve_reshape_shape(source->total_length);
  if (lhs && lhs->is_symbol())
    return list.build_contiguous_shaped_view(array, shape, 0, false);

  // No bare-name target to alias: read the elements into an independent copy.
  return converter_.build_numpy_descriptor_materialized_array(arg, &shape);
}

bool numpy_call_expr::axes_are_symbolic(
  const std::vector<python_list::strided_axis> &axes)
{
  return std::any_of(
    axes.begin(), axes.end(), [](const auto &axis) { return axis.symbolic(); });
}

// Resolves `arg` to an N-D descriptor when it names a numpy array that can
// become a view (assignment to a bare name) or a copy of a view.
bool numpy_call_expr::describe_view_operand(
  const nlohmann::json &arg,
  python_list &list,
  std::optional<python_list::strided_view_desc> &source)
{
  exprt *lhs = converter_.current_lhs;
  const bool as_view = lhs && lhs->is_symbol();
  if (!arg.is_object() || arg.value("_type", "") != "Name")
    return false;

  const std::string source_id =
    converter_.resolve_name_symbol_id(arg["id"].get<std::string>());
  if (
    source_id.empty() ||
    converter_.numpy_array_symbols_.count(source_id) == 0 ||
    (as_view && converter_.numpy_pointer_view_info_.count(
                  lhs->identifier().as_string()) != 0))
    return false;

  converter_.current_lhs = nullptr;
  const exprt array = converter_.get_expr(arg);
  converter_.current_lhs = lhs;

  source = list.describe_strided_view(array);
  return source.has_value();
}

exprt numpy_call_expr::emit_strided_result(
  python_list &list,
  const python_list::strided_view_desc &source,
  const std::vector<python_list::strided_axis> &axes,
  bool readonly)
{
  const exprt offset = from_integer(0, size_type());
  const exprt *lhs = converter_.current_lhs;
  return lhs && lhs->is_symbol()
           ? list.register_strided_view(source, offset, axes, readonly)
           : list.copy_strided_view(source, offset, axes);
}

// ravel/flatten of a view that cannot alias (non-contiguous, or flatten, which
// always copies) or that has no name to bind to: an independent row-major copy.
std::optional<exprt> numpy_call_expr::try_build_view_flatten_copy()
{
  const std::string &function = function_id_.get_function();
  if (
    (function != "ravel" && function != "flatten") ||
    call_["args"].size() != 1 || find_keyword_arg("order"))
    return std::nullopt;

  const nlohmann::json &arg = call_["args"][0];
  if (!arg.is_object() || arg.value("_type", "") != "Name")
    return std::nullopt;
  const std::string source_id =
    converter_.resolve_name_symbol_id(arg["id"].get<std::string>());
  if (
    source_id.empty() ||
    converter_.numpy_pointer_view_info_.count(source_id) == 0)
    return std::nullopt;

  exprt *lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  const exprt array = converter_.get_expr(arg);
  converter_.current_lhs = lhs;

  python_list list(converter_, call_);
  const std::optional<python_list::strided_view_desc> source =
    list.describe_strided_view(array);
  if (!source)
    return std::nullopt;
  if (axes_are_symbolic(source->axes))
    return list.try_copy_symbolic_view(
      arg, /*flatten=*/true, /*alias_if_contiguous=*/function == "ravel");
  long long total = 1;
  for (const auto &axis : source->axes)
    total *= axis.extent;
  const std::vector<std::size_t> flat{static_cast<std::size_t>(total)};
  return list.copy_strided_view(
    *source, from_integer(0, size_type()), source->axes, &flat);
}

static std::optional<long long> literal_int(const nlohmann::json &node)
{
  numeric_value value;
  if (!try_extract_numeric_constant(node, value) || !value.is_int)
    return std::nullopt;
  return value.int_value;
}

// A literal axis normalized against `rank`; nullopt when out of range.
static std::optional<long long>
literal_axis(const nlohmann::json &node, long long rank)
{
  std::optional<long long> axis = literal_int(node);
  if (axis && *axis < 0)
    *axis += rank;
  if (!axis || *axis < 0 || *axis >= rank)
    return std::nullopt;
  return axis;
}

// The permutation spelled by transpose's explicit `axes` tuple.
static std::optional<std::vector<long long>>
transpose_axes_order(const nlohmann::json &axes, long long rank)
{
  if (
    !axes.is_object() ||
    (axes.value("_type", "") != "Tuple" && axes.value("_type", "") != "List") ||
    axes["elts"].size() != static_cast<std::size_t>(rank))
    return std::nullopt;
  std::vector<long long> order;
  for (const auto &element : axes["elts"])
  {
    std::optional<long long> axis = literal_axis(element, rank);
    if (!axis)
      return std::nullopt;
    order.push_back(*axis);
  }
  std::vector<long long> sorted = order;
  std::sort(sorted.begin(), sorted.end());
  for (long long i = 0; i < rank; ++i)
    if (sorted[static_cast<std::size_t>(i)] != i)
      return std::nullopt;
  return order;
}

// Source axis for each result axis of transpose/swapaxes/moveaxis.
static std::optional<std::vector<long long>> axis_permutation_order(
  const std::string &function,
  const nlohmann::json &args,
  long long rank)
{
  std::vector<long long> order(static_cast<std::size_t>(rank));
  std::iota(order.begin(), order.end(), 0);
  if (function == "transpose" && args.size() == 1)
  {
    std::reverse(order.begin(), order.end());
    return order;
  }
  if (function == "transpose" && args.size() == 2)
    return transpose_axes_order(args[1], rank);
  if (function == "transpose" || args.size() != 3)
    return std::nullopt;
  const std::optional<long long> first = literal_axis(args[1], rank);
  const std::optional<long long> second = literal_axis(args[2], rank);
  if (!first || !second)
    return std::nullopt;
  if (function == "swapaxes")
    std::swap(
      order[static_cast<std::size_t>(*first)],
      order[static_cast<std::size_t>(*second)]);
  else
  {
    order.erase(order.begin() + *first);
    order.insert(order.begin() + *second, *first);
  }
  return order;
}

std::optional<exprt> numpy_call_expr::try_build_axis_permutation_view()
{
  const std::string &function = function_id_.get_function();
  if (
    (function != "transpose" && function != "swapaxes" &&
     function != "moveaxis") ||
    call_["args"].empty())
    return std::nullopt;

  std::optional<python_list::strided_view_desc> source;
  python_list list(converter_, call_);
  if (
    !describe_view_operand(call_["args"][0], list, source) ||
    source->axes.empty())
    return std::nullopt;

  const std::optional<std::vector<long long>> order = axis_permutation_order(
    function, call_["args"], static_cast<long long>(source->axes.size()));
  if (!order)
    return std::nullopt;

  std::vector<python_list::strided_axis> permuted;
  for (long long axis : *order)
    permuted.push_back(source->axes[static_cast<std::size_t>(axis)]);
  return emit_strided_result(list, *source, permuted, false);
}

// squeeze: drops size-1 axes (or only the named one). Which extents equal 1
// is only known at run time for a symbolic axis, so those decline.
static std::optional<std::vector<python_list::strided_axis>> squeeze_view_axes(
  const std::vector<python_list::strided_axis> &axes,
  const nlohmann::json &args)
{
  const long long rank = static_cast<long long>(axes.size());
  if (
    args.size() > 2 ||
    std::any_of(axes.begin(), axes.end(), [](const auto &axis) {
      return axis.symbolic();
    }))
    return std::nullopt;
  std::optional<long long> only_axis;
  if (args.size() == 2)
  {
    only_axis = literal_axis(args[1], rank);
    if (!only_axis || axes[*only_axis].extent != 1)
      return std::nullopt;
  }
  std::vector<python_list::strided_axis> kept;
  for (long long axis = 0; axis < rank; ++axis)
    if (axes[axis].extent != 1 || (only_axis && *only_axis != axis))
      kept.push_back(axes[axis]);
  return kept;
}

// expand_dims: inserts a size-1 axis whose stride keeps the layout
// row-major-consistent.
static std::optional<std::vector<python_list::strided_axis>>
expand_dims_view_axes(
  std::vector<python_list::strided_axis> axes,
  const nlohmann::json &args)
{
  const long long rank = static_cast<long long>(axes.size());
  if (args.size() != 2)
    return std::nullopt;
  const std::optional<long long> axis = literal_axis(args[1], rank + 1);
  if (!axis || (*axis < rank && axes[*axis].symbolic()))
    return std::nullopt;
  python_list::strided_axis inserted;
  inserted.extent = 1;
  inserted.stride = *axis < rank ? axes[*axis].extent * axes[*axis].stride : 1;
  axes.insert(axes.begin() + *axis, inserted);
  return axes;
}

static std::optional<std::vector<long long>>
literal_broadcast_shape(const nlohmann::json &target)
{
  std::vector<long long> shape;
  const bool sequence =
    target.is_object() && (target.value("_type", "") == "Tuple" ||
                           target.value("_type", "") == "List");
  for (const auto &element :
       sequence ? target["elts"] : nlohmann::json::array({target}))
  {
    const std::optional<long long> dim = literal_int(element);
    if (!dim || *dim < 0)
      return std::nullopt;
    shape.push_back(*dim);
  }
  return shape;
}

// broadcast_to: aligns from the right; a size-1 (or missing) axis repeats
// with stride 0.
static std::optional<std::vector<python_list::strided_axis>>
broadcast_view_axes(
  const std::vector<python_list::strided_axis> &axes,
  const nlohmann::json &args)
{
  if (args.size() < 2)
    return std::nullopt;
  const std::optional<std::vector<long long>> new_shape =
    literal_broadcast_shape(args[1]);
  if (!new_shape || new_shape->size() < axes.size() || new_shape->empty())
    return std::nullopt;

  std::vector<python_list::strided_axis> broadcast(new_shape->size());
  const std::size_t lead = new_shape->size() - axes.size();
  for (std::size_t i = 0; i < new_shape->size(); ++i)
    broadcast[i].extent = (*new_shape)[i];
  for (std::size_t axis = 0; axis < axes.size(); ++axis)
  {
    const long long target_dim = (*new_shape)[lead + axis];
    if (!axes[axis].symbolic() && axes[axis].extent == target_dim)
      broadcast[lead + axis] = axes[axis];
    else if (axes[axis].symbolic() || axes[axis].extent != 1)
      return std::nullopt;
  }
  return broadcast;
}

std::optional<exprt> numpy_call_expr::try_build_shape_only_view()
{
  const std::string &function = function_id_.get_function();
  if (
    (function != "squeeze" && function != "expand_dims" &&
     function != "broadcast_to") ||
    call_["args"].empty())
    return std::nullopt;

  const nlohmann::json &arg = call_["args"][0];
  std::optional<python_list::strided_view_desc> source;
  python_list list(converter_, call_);
  if (!describe_view_operand(arg, list, source))
    return std::nullopt;
  if (
    function == "broadcast_to" && json_utils::has_multiple_assignments_in_scope(
                                    arg.value("id", ""),
                                    converter_.current_function_name(),
                                    converter_.ast()))
    return std::nullopt;

  std::optional<std::vector<python_list::strided_axis>> axes;
  if (function == "squeeze")
    axes = squeeze_view_axes(source->axes, call_["args"]);
  else if (function == "expand_dims")
    axes = expand_dims_view_axes(source->axes, call_["args"]);
  else
    axes = broadcast_view_axes(source->axes, call_["args"]);
  if (!axes || axes->empty())
    return std::nullopt;

  return emit_strided_result(
    list, *source, *axes, /*readonly=*/function == "broadcast_to");
}

std::optional<exprt> numpy_call_expr::try_materialize_descriptor_copy_call()
{
  if (function_id_.get_function() != "copy")
    return std::nullopt;

  if (call_["args"].empty())
    throw std::runtime_error("TypeError: numpy.copy() requires an array");

  if (is_string_operand(call_["args"][0]))
  {
    const exprt source = converter_.get_expr(call_["args"][0]);
    symbolt &copy = converter_.create_tmp_symbol(
      call_, "$numpy_string_copy$", source.type(), exprt());
    code_declt decl(symbol_expr(copy));
    decl.operands().push_back(source);
    decl.location() = converter_.get_location_from_decl(call_);
    converter_.current_block->copy_to_operands(decl);
    converter_.numpy_result_is_fresh_copy_ = true;
    return symbol_expr(copy);
  }

  return converter_.build_numpy_descriptor_materialized_array(call_["args"][0]);
}

std::optional<exprt> numpy_call_expr::try_materialize_descriptor_array_call(
  nlohmann::json &array_arg)
{
  if (function_id_.get_function() != "array")
    return std::nullopt;

  if (
    std::optional<exprt> copied =
      converter_.build_numpy_descriptor_materialized_array(array_arg))
    return copied;

  // The literal-only fallback in get() would type anything else, such as a
  // name bound to a Python list, as a nondet value of unknown shape.
  if (!array_arg.contains("elts"))
    throw std::runtime_error(
      "TypeError: numpy.array() of a value that is not a numpy array or a "
      "list or tuple literal is not supported");
  return std::nullopt;
}

// An "axis" keyword can only still be present here with value None: any
// other axis value is already handled (accepted or rejected) by the
// axis-aware fast path this is called after declining (see
// try_reduce_descriptor_call_along_axis / try_argmin_argmax_along_axis,
// which return nullopt for axis=None specifically, meaning "flatten").
// Reject every other keyword as before.
static bool numpy_reducer_has_unsupported_keywords(const nlohmann::json &call)
{
  if (!call.contains("keywords"))
    return false;
  for (const auto &kw : call["keywords"])
    if (kw.value("arg", "") != "axis" || !is_json_none_literal(kw["value"]))
      return true;
  return false;
}

static exprt numpy_cast_to_double(const exprt &value)
{
  return value.type() == double_type() ? value
                                       : typecast_exprt(value, double_type());
}

static exprt reduce_numpy_descriptor_values(
  const std::string &function,
  const std::vector<exprt> &elems)
{
  if (function == "mean")
  {
    exprt total = numpy_cast_to_double(elems.front());
    for (std::size_t i = 1; i < elems.size(); ++i)
      total = python_expr::build_add(
        total, numpy_cast_to_double(elems[i]), double_type());
    // div_exprt's 2-arg constructor leaves .type() nil -- the scalar (no
    // axis) caller relies on current_lhs retyping to fix that up
    // downstream, but the axis-aware caller above consumes this result
    // directly to build an array element type from it, so it needs a real
    // type here.
    exprt mean = div_exprt(
      total, from_double(static_cast<double>(elems.size()), double_type()));
    mean.type() = double_type();
    return mean;
  }

  if (function == "sum")
  {
    exprt total = elems.front();
    for (std::size_t i = 1; i < elems.size(); ++i)
      total = python_expr::build_add(total, elems[i], total.type());
    return total;
  }

  if (function == "min" || function == "max")
  {
    exprt result = elems.front();
    for (std::size_t i = 1; i < elems.size(); ++i)
    {
      const irep_idt relation = function == "min" ? "<" : ">";
      result = if_exprt(
        binary_relation_exprt(elems[i], relation, result), elems[i], result);
    }
    return result;
  }

  throw std::runtime_error("unsupported numpy descriptor reducer");
}

// axis=0 reduces each column (one result per column, walking down rows);
// axis=1 reduces each row (one result per row, walking across columns).
// elems is row-major flat, matching
// build_numpy_descriptor_materialized_elements's own iteration order, so a row
// is a contiguous run and a column is a fixed-stride walk.
static exprt reduce_numpy_descriptor_values_along_axis(
  const std::string &function,
  const std::vector<std::size_t> &shape,
  const std::vector<exprt> &elems,
  long long axis,
  const type_handler &th)
{
  const std::size_t rows = shape[0];
  const std::size_t cols = shape[1];
  const std::size_t out_len = axis == 0 ? cols : rows;

  std::vector<exprt> results;
  results.reserve(out_len);
  for (std::size_t k = 0; k < out_len; ++k)
  {
    std::vector<exprt> slice;
    if (axis == 0)
    {
      slice.reserve(rows);
      for (std::size_t row = 0; row < rows; ++row)
        slice.push_back(elems[(row * cols) + k]);
    }
    else
    {
      slice.reserve(cols);
      for (std::size_t col = 0; col < cols; ++col)
        slice.push_back(elems[(k * cols) + col]);
    }
    results.push_back(reduce_numpy_descriptor_values(function, slice));
  }
  return build_1d_numpy_array_value(results, th);
}

// Literal axis= keyword only (Commit 6's recut: no positional axis, no
// symbolic axis). Returns nullopt when absent or explicitly None -- both
// mean "flatten", falling through to the existing no-axis path. Throws for
// a present-but-non-literal axis.
static std::optional<long long> extract_literal_axis_keyword(
  const nlohmann::json *axis_kw,
  const std::string &function)
{
  // axis=None is a Constant node whose value is JSON null, not a bare JSON
  // null at this position -- axis_kw->is_null() alone never matches that
  // shape, so an explicit axis=None fell through to the literal-axis
  // extraction below and threw "requires a literal axis" instead of being
  // treated as "flatten" like an absent axis= is.
  if (
    axis_kw == nullptr || axis_kw->is_null() || is_json_none_literal(*axis_kw))
    return std::nullopt;

  numeric_value axis_value;
  if (!try_extract_numeric_constant(*axis_kw, axis_value) || !axis_value.is_int)
    throw std::runtime_error(
      "TypeError: numpy." + function + "() requires a literal axis");
  return axis_value.int_value;
}

// Split out of try_reduce_descriptor_call to keep that function's own
// decision count low: returns nullopt when no axis= keyword is given (or
// it's explicitly None), meaning the caller should fall through to its own
// flattened reduction unchanged.
std::optional<exprt> numpy_call_expr::try_reduce_descriptor_call_along_axis(
  const std::string &function,
  const std::pair<std::vector<std::size_t>, std::vector<exprt>> &materialized)
{
  std::optional<long long> axis =
    extract_literal_axis_keyword(find_keyword_arg("axis"), function);
  if (!axis)
    return std::nullopt;

  if (
    numpy_reducer_has_unsupported_keywords_besides_axis(call_) ||
    call_["args"].size() > 1)
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() does not support keepdims, where, out, initial or dtype "
      "arguments yet");

  if (materialized.first.size() != 2)
    throw std::runtime_error(
      "TypeError: numpy." + function + "() axis requires a 2-D array");

  if (materialized.first[0] == 0 || materialized.first[1] == 0)
    throw std::runtime_error(
      "ValueError: zero-size array to numpy." + function +
      "() reduction has no identity");

  const long long normalized =
    normalize_reducer_axis(*axis, materialized.first.size());
  return reduce_numpy_descriptor_values_along_axis(
    function,
    materialized.first,
    materialized.second,
    normalized,
    type_handler_);
}

// argmin/argmax have no descriptor-call fast path (try_reduce_descriptor_call
// only covers sum/mean/min/max), so this is checked directly against the
// already-resolved array node from get()'s own flattened extraction, ahead
// of reject_unsupported_flattened_reducer_keywords's generic rejection.
// Scans the k-th output slot's inner_len-long run (a column when reducing
// along axis 0, a row along axis 1) and returns the local index of its
// best element. Split out of try_argmin_argmax_along_axis to keep that
// function's own decision count down -- same reasoning as
// get_arange_expr()/try_get_pointer_view_call_result().
static std::size_t argmin_argmax_axis_best_index(
  const std::string &function,
  const std::vector<std::vector<numeric_value>> &values_2d,
  long long normalized_axis,
  std::size_t k,
  std::size_t inner_len)
{
  std::size_t best_idx = 0;
  double best =
    to_double(normalized_axis == 0 ? values_2d[0][k] : values_2d[k][0]);
  for (std::size_t i = 1; i < inner_len; ++i)
  {
    const double current =
      to_double(normalized_axis == 0 ? values_2d[i][k] : values_2d[k][i]);
    if (
      (function == "argmin" && current < best) ||
      (function == "argmax" && current > best))
    {
      best = current;
      best_idx = i;
    }
  }
  return best_idx;
}

std::optional<exprt> numpy_call_expr::try_argmin_argmax_along_axis(
  const std::string &function,
  const nlohmann::json &arg)
{
  std::optional<long long> axis =
    extract_literal_axis_keyword(find_keyword_arg("axis"), function);
  if (!axis)
    return std::nullopt;

  if (
    numpy_reducer_has_unsupported_keywords_besides_axis(call_) ||
    call_["args"].size() > 1)
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() does not support keepdims, out, where, initial or dtype "
      "arguments yet");

  std::vector<std::vector<numeric_value>> values_2d;
  if (
    !try_extract_numeric_2d_list(arg, values_2d) || values_2d.empty() ||
    values_2d.front().empty())
    throw std::runtime_error(
      "TypeError: numpy." + function + "() axis requires a 2-D array");

  const long long normalized = normalize_reducer_axis(*axis, 2);
  const std::size_t rows = values_2d.size();
  const std::size_t cols = values_2d.front().size();
  const std::size_t out_len = normalized == 0 ? cols : rows;
  const std::size_t inner_len = normalized == 0 ? rows : cols;

  std::vector<exprt> results;
  results.reserve(out_len);
  for (std::size_t k = 0; k < out_len; ++k)
  {
    const std::size_t best_idx = argmin_argmax_axis_best_index(
      function, values_2d, normalized, k, inner_len);
    nlohmann::json out;
    out["_type"] = "Constant";
    out["value"] = static_cast<int64_t>(best_idx);
    results.push_back(converter_.get_expr(out));
  }
  return build_1d_numpy_array_value(results, type_handler_);
}

std::optional<exprt> numpy_call_expr::try_argmin_argmax_axis_result(
  const std::string &function,
  const nlohmann::json &arg)
{
  if (function != "argmin" && function != "argmax")
    return std::nullopt;
  return try_argmin_argmax_along_axis(function, arg);
}

static bool has_constant_shape(const typet &type)
{
  return !type.is_array() || (to_array_type(type).size().is_constant() &&
                              has_constant_shape(type.subtype()));
}

using json_utils::is_none_literal;

static const nlohmann::json *
keyword_value(const nlohmann::json &call, const std::string &name)
{
  if (!call.contains("keywords"))
    return nullptr;
  for (const auto &kw : call["keywords"])
    if (kw.value("arg", "") == name)
      return &kw["value"];
  return nullptr;
}

// The first keyword the ufunc lowering does not handle: where= and out= are
// lowered, and dtype=float leaves the result unchanged; dtype=float raises
// for a ufunc without a float loop, as isnan.
static std::optional<std::string>
unhandled_ufunc_keyword(const nlohmann::json &call, bool has_float_loop = true)
{
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
  {
    const std::string arg = kw.value("arg", "");
    const nlohmann::json &value = kw["value"];
    const bool float64 =
      value.value("id", "") == "float" || value.value("attr", "") == "float64";
    if (
      arg != "out" && arg != "where" &&
      !(arg == "dtype" && float64 && has_float_loop))
      return arg;
  }
  return std::nullopt;
}

// Whether the call masks its result with where= or writes it to an out=
// array, given as a keyword or as the argument after the inputs.
static bool masks_or_writes(const nlohmann::json &call, std::size_t arity)
{
  const nlohmann::json *out = keyword_value(call, "out");
  return call["args"].size() > arity || keyword_value(call, "where") ||
         (out && !is_none_literal(*out));
}

static void reject_ufunc_keywords_and_arity(
  const nlohmann::json &call,
  const std::string &function,
  std::size_t arity,
  bool has_float_loop = true)
{
  if (
    std::optional<std::string> keyword =
      unhandled_ufunc_keyword(call, has_float_loop))
    throw std::runtime_error(
      "TypeError: numpy." + function + "() keyword '" + *keyword +
      "' is not supported");
  const std::size_t given = call["args"].size();
  if (given < arity)
    throw std::runtime_error(
      "TypeError: numpy." + function + "() takes " + std::to_string(arity) +
      " positional arguments, got " + std::to_string(given));
  if (given > arity + 1)
    throw std::runtime_error(
      "TypeError: " + function + "() takes from " + std::to_string(arity) +
      " to " + std::to_string(arity + 1) + " positional arguments but " +
      std::to_string(given) + " were given");
}

// A ufunc whose where= or out= is not lowered is refused rather than
// computed as if the keyword were absent.
static void reject_unlowered_ufunc_keywords(
  const nlohmann::json &call,
  const std::string &function)
{
  static const std::set<std::string> ufuncs = {
    "abs",
    "absolute",
    "add",
    "bitwise_and",
    "bitwise_count",
    "bitwise_invert",
    "bitwise_left_shift",
    "bitwise_not",
    "bitwise_or",
    "bitwise_right_shift",
    "bitwise_xor",
    "ceil",
    "conj",
    "conjugate",
    "copysign",
    "deg2rad",
    "degrees",
    "divide",
    "divmod",
    "equal",
    "fabs",
    "float_power",
    "floor",
    "floor_divide",
    "fmax",
    "fmin",
    "fmod",
    "frexp",
    "gcd",
    "greater",
    "greater_equal",
    "heaviside",
    "invert",
    "isnat",
    "lcm",
    "ldexp",
    "left_shift",
    "less",
    "less_equal",
    "logaddexp",
    "logaddexp2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "matmul",
    "matvec",
    "maximum",
    "minimum",
    "mod",
    "modf",
    "multiply",
    "negative",
    "nextafter",
    "not_equal",
    "positive",
    "pow",
    "power",
    "rad2deg",
    "radians",
    "reciprocal",
    "remainder",
    "right_shift",
    "sign",
    "signbit",
    "spacing",
    "square",
    "subtract",
    "true_divide",
    "trunc",
    "vecdot",
    "vecmat"};
  if (!ufuncs.count(function))
    return;
  for (const char *name : {"where", "out"})
    if (const nlohmann::json *value = keyword_value(call, name))
      if (!is_none_literal(*value) || std::string(name) == "where")
        throw std::runtime_error(
          "TypeError: numpy." + function + "() keyword '" + name +
          "' is not supported");
}

// Calls answered before the general paths: the scalar functions whose
// operational model is their whole definition (building them as a binary
// operation has no operator to use), and any()/all().
std::optional<exprt>
numpy_call_expr::try_early_result(const std::string &function)
{
  if (std::optional<exprt> refused = try_refused_operand_kind(function))
    return refused;
  if (std::optional<exprt> narrow = try_narrow_operand_call(function))
    return narrow;

  static const std::set<std::string> model_only = {"nextafter", "isclose"};
  if (std::optional<exprt> predicate = try_float_predicate(function))
    return predicate;
  if (std::optional<exprt> bounded = try_bounded_ufunc(function))
    return bounded;
  if (std::optional<exprt> math = try_runtime_math(function))
    return math;
  if (std::optional<exprt> power = try_runtime_power(function))
    return power;
  if (std::optional<exprt> arithmetic = try_arithmetic_ufunc(function))
    return arithmetic;
  reject_unlowered_ufunc_keywords(call_, function);
  if (!model_only.count(function))
    return try_any_all_result(function);
  for (const nlohmann::json &arg : call_["args"])
  {
    const std::string type = arg.value("_type", "");
    const bool array =
      type == "List" || type == "Tuple" ||
      (type == "Name" &&
       converter_.numpy_array_symbols_.count(
         converter_.resolve_name_symbol_id(arg["id"].get<std::string>())));
    if (array)
      throw std::runtime_error(
        "TypeError: numpy." + function + "() over arrays is not supported");
  }
  return function_call_expr::get();
}

std::optional<exprt>
numpy_call_expr::try_any_all_result(const std::string &function)
{
  if (function != "any" && function != "all")
    return std::nullopt;
  return function == "any" ? handle_any() : handle_all();
}

exprt numpy_call_expr::empty_reducer_identity_result(
  const std::string &function) const
{
  if (function == "sum")
  {
    nlohmann::json out;
    out["_type"] = "Constant";
    out["value"] = 0;
    return converter_.get_expr(out);
  }
  if (function == "prod")
  {
    nlohmann::json out;
    out["_type"] = "Constant";
    out["value"] = 1;
    return converter_.get_expr(out);
  }
  throw std::runtime_error(
    "ValueError: numpy." + function + "() arg is an empty sequence");
}

std::optional<exprt>
numpy_call_expr::try_reduce_descriptor_call(const std::string &function)
{
  if (
    function != "sum" && function != "mean" && function != "min" &&
    function != "max")
    return std::nullopt;

  if (call_["args"].empty())
    return std::nullopt;

  auto materialized = converter_.build_numpy_descriptor_materialized_elements(
    call_["args"][0],
    "TypeError: numpy descriptor reducers currently support rank 1 or 2 "
    "arrays");
  if (!materialized)
    return std::nullopt;

  if (
    std::optional<exprt> axis_result =
      try_reduce_descriptor_call_along_axis(function, *materialized))
    return axis_result;

  if (numpy_reducer_has_unsupported_keywords(call_) || call_["args"].size() > 1)
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() does not support axis, keepdims, where, out, initial or dtype "
      "arguments yet");

  if (materialized->second.empty())
  {
    if (function == "sum")
    {
      nlohmann::json zero{
        {"_type", "Constant"}, {"value", 0}, {"kind", nullptr}};
      return converter_.get_expr(zero);
    }

    throw std::runtime_error(
      "ValueError: numpy." + function + "() arg is an empty sequence");
  }

  return reduce_numpy_descriptor_values(function, materialized->second);
}

void numpy_call_expr::reject_unsupported_nditer_keywords(
  const nlohmann::json &arg) const
{
  if (!call_.contains("keywords"))
    return;

  for (const auto &kw : call_["keywords"])
  {
    if (kw["_type"] != "keyword" || kw["arg"].is_null())
      continue;

    if (kw["arg"] == "flags")
      throw std::runtime_error(
        "TypeError: numpy.nditer() flags are not supported");

    if (kw["arg"] == "op_flags")
    {
      if (converter_.is_numpy_readonly_view_arg(arg))
        throw std::runtime_error(
          "ValueError: assignment destination is read-only");
      throw std::runtime_error(
        "TypeError: numpy.nditer() op_flags are not supported");
    }

    throw std::runtime_error(
      "TypeError: numpy.nditer() keyword '" + kw["arg"].get<std::string>() +
      "' is not supported");
  }
}

void numpy_call_expr::reject_unsupported_transpose_axes_rank(
  const std::string &function)
{
  if (
    function != "transpose" || !call_.contains("args") ||
    !call_["args"].is_array() || call_["args"].size() < 2)
    return;

  exprt *saved_lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  try
  {
    exprt source_expr = converter_.get_expr(call_["args"][0]);
    converter_.current_lhs = saved_lhs;
    if (type_handler_.get_array_type_shape(source_expr.type()).size() > 2)
      throw std::runtime_error(
        "TypeError: numpy.transpose currently supports up to 2D arrays");
  }
  catch (...)
  {
    converter_.current_lhs = saved_lhs;
    throw;
  }
}

// try_reduce_descriptor_call already rejects unsupported keywords for
// sum/mean/min/max when the argument is a tracked array/view; this covers
// the flattened fallback path for those (a genuine inline literal, not a
// tracked symbol) and the only path argmin/argmax ever take (they have no
// descriptor-call fast path). Without it, a keyword here (e.g.
// a.sum(initial=10), rewritten to np.sum(a, initial=10)) was silently
// dropped by the extraction that follows instead of being honoured or
// rejected (ADR-NP-003 principle 3).
void numpy_call_expr::reject_unsupported_flattened_reducer_keywords(
  const std::string &function) const
{
  if (numpy_reducer_has_unsupported_keywords(call_) || call_["args"].size() > 1)
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() does not support axis, keepdims, where, out, initial or dtype "
      "arguments yet");
}

template <typename T>
static auto create_list(int size, T default_value)
{
  nlohmann::json list;
  list["_type"] = "List";
  for (int i = 0; i < size; ++i)
  {
    list["elts"].push_back({{"_type", "Constant"}, {"value", default_value}});
  }
  return list;
}

static auto create_list(int size, const nlohmann::json &default_value)
{
  nlohmann::json list;
  list["_type"] = "List";
  list["elts"] = nlohmann::json::array();
  for (int i = 0; i < size; ++i)
  {
    list["elts"].push_back(default_value);
  }
  return list;
}

template <typename T>
static auto create_list(const std::vector<T> &vector)
{
  nlohmann::json list;
  list["_type"] = "List";
  for (const auto &v : vector)
  {
    list["elts"].push_back({{"_type", "Constant"}, {"value", v}});
  }
  return list;
}

static typet build_ndarray_type(
  const type_handler &type_handler,
  const typet &elem_type,
  long long dim)
{
  if (dim > std::numeric_limits<int>::max())
    throw std::runtime_error(
      "ValueError: array size overflows during creation");
  return type_handler.build_array(elem_type, static_cast<int>(dim));
}

static typet build_ndarray_type(
  const type_handler &type_handler,
  const typet &elem_type,
  const std::vector<long long> &dims,
  std::size_t dim_idx)
{
  if (dim_idx == dims.size() - 1)
    return build_ndarray_type(type_handler, elem_type, dims[dim_idx]);

  typet child_type =
    build_ndarray_type(type_handler, elem_type, dims, dim_idx + 1);
  return build_ndarray_type(type_handler, child_type, dims[dim_idx]);
}

static exprt make_nondet_ndarray(
  const type_handler &type_handler,
  const typet &elem_type,
  const std::vector<long long> &dims,
  std::size_t dim_idx,
  const locationt &location)
{
  typet array_type = build_ndarray_type(type_handler, elem_type, dims, dim_idx);
  exprt result = gen_zero(array_type);
  auto &operands = result.operands();
  operands.clear();

  for (long long i = 0; i < dims[dim_idx]; ++i)
  {
    if (dim_idx == dims.size() - 1)
    {
      exprt elem("sideeffect", elem_type);
      elem.statement("nondet");
      elem.location() = location;
      operands.push_back(elem);
    }
    else
    {
      operands.push_back(make_nondet_ndarray(
        type_handler, elem_type, dims, dim_idx + 1, location));
    }
  }

  return result;
}

static exprt make_filled_ndarray(
  const type_handler &type_handler,
  const typet &elem_type,
  const std::vector<long long> &dims,
  std::size_t dim_idx,
  const exprt &fill)
{
  typet array_type = build_ndarray_type(type_handler, elem_type, dims, dim_idx);
  exprt result = gen_zero(array_type);
  auto &operands = result.operands();
  operands.clear();

  for (long long i = 0; i < dims[dim_idx]; ++i)
  {
    if (dim_idx == dims.size() - 1)
      operands.push_back(
        fill.type() == elem_type
          ? fill
          : python_expr::build_plain_typecast(fill, elem_type));
    else
      operands.push_back(
        make_filled_ndarray(type_handler, elem_type, dims, dim_idx + 1, fill));
  }

  return result;
}

static exprt make_numpy_one(const typet &type)
{
  const type2tc kind = scalar_probe_type(type);
  if (is_bool_type(kind))
    return migrate_expr_back(gen_true_expr());
  if (is_floatbv_type(kind))
    return from_double(1.0, type);
  return from_integer(1, type);
}

template <typename T>
static auto create_binary_op(
  const std::string &op,
  const std::string &type,
  const T &lhs,
  const T &rhs)
{
  nlohmann::json left, right;

  if (type == kName)
  {
    left = {{"_type", type}, {"id", lhs}};
    right = {{"_type", type}, {"id", rhs}};
  }
  else
  {
    left = {{"_type", type}, {"value", lhs}};
    right = {{"_type", type}, {"value", rhs}};
  }

  nlohmann::json bin_op = {
    {"_type", "BinOp"},
    {"left", left},
    {"op", {{"_type", op}}},
    {"right", right}};

  return bin_op;
}

// A `U<n>` spelling as its name; `V` and `S` have no model and reject.
static std::optional<std::string> sized_numpy_dtype(const std::string &name)
{
  const bool sized =
    name.size() > 1 &&
    std::all_of(name.begin() + 1, name.end(), [](unsigned char c) {
      return std::isdigit(c) != 0;
    });
  if (name[0] == 'V' && (sized || name.size() == 1))
    throw std::runtime_error("TypeError: numpy void dtypes are not supported");
  if (name[0] == 'S' && (sized || name.size() == 1))
    throw std::runtime_error("TypeError: numpy bytes dtypes are not supported");
  if (name[0] != 'U' || !sized)
    return std::nullopt;
  constexpr std::size_t max_numpy_string_width = 1024;
  const std::string digits = name.substr(1);
  if (
    digits.size() > 4 || std::stoul(digits) == 0 ||
    std::stoul(digits) > max_numpy_string_width)
    throw std::runtime_error(
      "TypeError: numpy string width " + digits + " is not supported");
  return name;
}

// Reduces a dtype spelling to its canonical name; a spelling it does not know
// is returned as written. A code or width NumPy accepts but the model does not
// is rejected specifically, never read as another dtype.
static std::string normalize_numpy_dtype_name(const std::string &dtype)
{
  static const std::map<std::string, std::string> aliases = {
    {"bool_", "bool"},
    {"?", "bool"},
    {"b1", "bool"},
    {"int", "int64"},
    {"int_", "int64"},
    {"i8", "int64"},
    {"l", "int64"},
    {"q", "int64"},
    {"intp", "int64"},
    {"longlong", "int64"},
    {"long", "int64"},
    {"uint", "uint64"},
    {"uint_", "uint64"},
    {"u8", "uint64"},
    {"L", "uint64"},
    {"Q", "uint64"},
    {"uintp", "uint64"},
    {"ulonglong", "uint64"},
    {"ulong", "uint64"},
    {"i1", "int8"},
    {"b", "int8"},
    {"byte", "int8"},
    {"i2", "int16"},
    {"h", "int16"},
    {"short", "int16"},
    {"i4", "int32"},
    {"i", "int32"},
    {"intc", "int32"},
    {"u1", "uint8"},
    {"B", "uint8"},
    {"ubyte", "uint8"},
    {"u2", "uint16"},
    {"H", "uint16"},
    {"ushort", "uint16"},
    {"u4", "uint32"},
    {"I", "uint32"},
    {"uintc", "uint32"},
    {"float", "float64"},
    {"float_", "float64"},
    {"f8", "float64"},
    {"d", "float64"},
    {"double", "float64"},
    {"f4", "float32"},
    {"f", "float32"},
    {"single", "float32"},
    {"f2", "float16"},
    {"e", "float16"},
    {"half", "float16"},
    {"complex", "complex128"},
    {"complex_", "complex128"},
    {"c16", "complex128"},
    {"D", "complex128"},
    {"cdouble", "complex128"},
    {"c8", "complex64"},
    {"F", "complex64"},
    {"csingle", "complex64"},
    {"str_", "str"},
    {"unicode", "str"},
    {"U", "str"},
    {"object_", "object"},
    {"O", "object"}};
  std::string name = dtype;
  if (name.size() > 1 && (name[0] == '<' || name[0] == '=' || name[0] == '|'))
    name = name.substr(1);
  else if (name.size() > 1 && name[0] == '>')
    throw std::runtime_error(
      "TypeError: a non-native numpy byte order is not supported");
  if (name.empty())
    return name;
  if (std::optional<std::string> sized = sized_numpy_dtype(name))
    return *sized;
  const auto alias = aliases.find(name);
  return alias == aliases.end() ? name : alias->second;
}

// The scalar dtypes a constructor can store, plus object, which every
// constructor rejects with its own diagnostic further on.
static bool is_named_numpy_dtype(const std::string &dtype)
{
  if (numpy_dtype_from_name(dtype))
    return true;
  static const std::set<std::string> names = {
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "str",
    "object"};
  return names.count(dtype) != 0;
}

// A dtype= spelled as a call: np.dtype(...) builds a dtype object, which is
// structured when its argument lists fields.
[[noreturn]] static void reject_numpy_dtype_call(const nlohmann::json &call)
{
  const auto &args = call.value("args", nlohmann::json::array());
  const std::string first =
    args.empty() ? std::string() : args[0].value("_type", std::string());
  if (first == "List" || first == "Dict" || first == "Tuple")
    throw std::runtime_error(
      "TypeError: structured numpy dtypes are not supported");
  throw std::runtime_error("TypeError: numpy dtype objects are not supported");
}

// The dimensions of a zeros()/ones() shape tuple. A dimension known only at
// run time has no static bound to build the array with.
static std::vector<int>
literal_shape_dims(const nlohmann::json &elts, const std::string &function)
{
  std::vector<int> dims;
  for (const auto &e : elts)
  {
    if (e.value("_type", "") != "Constant" || !e["value"].is_number_integer())
      throw std::runtime_error(
        "TypeError: numpy." + function +
        "() with a shape tuple of run-time values is not supported");
    dims.push_back(e["value"].get<int>());
  }
  return dims;
}

static bool assigns_name(
  const nlohmann::json &node,
  const std::string &kind,
  const std::string &name)
{
  if (kind == "AnnAssign")
    return node["target"].value("id", "") == name;
  return kind == "Assign" && node["targets"].size() == 1 &&
         node["targets"][0].value("id", "") == name;
}

static void count_name_bindings(
  const nlohmann::json &node,
  const std::string &name,
  std::size_t &bindings,
  const nlohmann::json *&value)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (kind == "arg" && node.value("arg", "") == name)
      ++bindings;
    if (
      kind == "Name" && node.value("id", "") == name && node.contains("ctx") &&
      node["ctx"].value("_type", "") != "Load")
      ++bindings;
    if (assigns_name(node, kind, name))
      value = &node["value"];
  }
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      count_name_bindings(child, name, bindings, value);
}

// What `dt = np.int8` binds, when the program binds @p name nowhere else and to
// a spelling reading it twice cannot evaluate anything.
static const nlohmann::json *
stable_dtype_binding(const nlohmann::json &ast, const std::string &name)
{
  std::size_t bindings = 0;
  const nlohmann::json *value = nullptr;
  count_name_bindings(ast, name, bindings, value);
  if (bindings != 1 || value == nullptr)
    return nullptr;
  const std::string kind = value->value("_type", "");
  return kind == "Name" || kind == "Attribute" || kind == "Constant" ? value
                                                                     : nullptr;
}

static std::string
dtype_of_name(const std::string &id, const nlohmann::json &ast)
{
  const std::string name = normalize_numpy_dtype_name(id);
  // A program's own binding shadows a dtype code: `f = np.int8` is not float32.
  std::size_t bindings = 0;
  const nlohmann::json *value = nullptr;
  count_name_bindings(ast, id, bindings, value);
  if (bindings == 0 && is_named_numpy_dtype(name))
    return name;
  if (const nlohmann::json *bound = stable_dtype_binding(ast, id))
    return extract_numpy_dtype_name(*bound, ast);
  throw std::runtime_error("Unsupported dtype value: " + name);
}

// The single normalization of a dtype= argument: a scalar type named by a
// builtin, a numpy attribute or a string, or a specific rejection.
std::string extract_numpy_dtype_name(
  const nlohmann::json &dtype_node,
  const nlohmann::json &ast)
{
  const std::string node_type =
    dtype_node.is_object() ? dtype_node.value("_type", std::string()) : "";
  const bool numpy_attribute =
    node_type == "Attribute" &&
    dtype_node["value"].value("_type", std::string()) == "Name" &&
    is_imported_numpy_module_alias(ast, dtype_node["value"].value("id", ""));
  if (numpy_attribute)
    return normalize_numpy_dtype_name(dtype_node["attr"].get<std::string>());
  const bool is_string = node_type == "Constant" &&
                         dtype_node.contains("value") &&
                         dtype_node["value"].is_string() &&
                         !is_complex_annotated_constant(dtype_node);
  if (is_string)
    return normalize_numpy_dtype_name(dtype_node["value"].get<std::string>());
  if (node_type == "List" || node_type == "Dict" || node_type == "Tuple")
    throw std::runtime_error(
      "TypeError: structured numpy dtypes are not supported");
  if (node_type == "Call")
    reject_numpy_dtype_call(dtype_node);
  if (node_type != "Name")
    throw std::runtime_error(
      "TypeError: numpy dtype= must name a scalar type literally");
  return dtype_of_name(dtype_node["id"], ast);
}

static bool is_numpy_integer_dtype(const std::string &dtype)
{
  const auto parsed = numpy_dtype_from_name(dtype);
  return parsed && parsed->is_integer();
}

static bool is_numpy_float_dtype(const std::string &dtype)
{
  const auto parsed = numpy_dtype_from_name(dtype);
  return parsed && parsed->kind == numpy_dtypet::kindt::floating;
}

static bool is_numpy_complex_dtype(const std::string &dtype)
{
  return dtype == "complex64" || dtype == "complex128" || dtype == "complex";
}

// Whether the integer dtype @p dtype (int8 ... uint64) holds @p value.
static bool
numpy_integer_dtype_holds(long double value, const std::string &dtype)
{
  const numpy_dtypet parsed = *numpy_dtype_from_name(dtype);
  const int bits = parsed.bits;
  const bool is_unsigned = parsed.kind == numpy_dtypet::kindt::unsigned_integer;
  const long double low = is_unsigned ? 0.0L : -std::ldexp(1.0L, bits - 1);
  const long double high = std::ldexp(1.0L, is_unsigned ? bits : bits - 1);
  return value >= low && value < high;
}

// NumPy raises OverflowError for a Python integer its integer dtype cannot
// hold (NEP 50); an out-of-range float has no defined cast, so it is
// rejected rather than given one.
static void check_numpy_integer_cast(
  long double truncated,
  bool integral,
  const std::string &dtype)
{
  if (numpy_integer_dtype_holds(truncated, dtype))
    return;
  std::ostringstream value;
  value << std::fixed << std::setprecision(0) << truncated;
  if (integral)
    throw std::runtime_error(
      "OverflowError: Python integer " + value.str() + " out of bounds for " +
      dtype);
  throw std::runtime_error(
    "TypeError: casting an out-of-range float to " + dtype +
    " is not supported");
}

static nlohmann::json make_numpy_typed_constant(
  const scalar_value &value,
  const std::string &dtype,
  bool integral = false)
{
  const std::string normalized = normalize_numpy_dtype_name(dtype);

  if (normalized.empty())
    return {{"_type", "Constant"}, {"value", value.value.real()}};

  const auto parsed_target = numpy_dtype_from_name(normalized);
  if (parsed_target && parsed_target->kind == numpy_dtypet::kindt::string)
  {
    // Only an integer has one decimal spelling a bound can be put on.
    if (!integral)
      throw std::runtime_error(
        "TypeError: converting numbers to a numpy string dtype is not "
        "supported");
    return {
      {"_type", "Constant"},
      {"value", std::to_string(static_cast<long long>(value.value.real()))}};
  }

  if (normalized == "bool")
  {
    const bool bool_value =
      value.value.real() != 0.0 || value.value.imag() != 0.0;
    return {{"_type", "Constant"}, {"value", bool_value}};
  }

  if (is_numpy_integer_dtype(normalized))
  {
    if (value.is_complex && value.value.imag() != 0.0)
    {
      throw std::runtime_error(
        "TypeError: casting complex literals to integer dtype is not "
        "supported");
    }
    // NumPy's float->int dtype cast truncates toward zero (the same
    // semantics astype() already gets via a genuine IREP2 typecast_exprt in
    // function_call_expr::handle_numpy_astype -- see astype_float_to_int_
    // success, which pins 2.5 -> 2 and -1.9 -> -1). A rounding function
    // here would silently diverge from that (found in review: 1.5 -> 2
    // instead of 1).
    const long double truncated = std::trunc(value.value.real());
    check_numpy_integer_cast(truncated, integral, normalized);
    if (truncated >= std::ldexp(1.0L, 63))
      return {
        {"_type", "Constant"}, {"value", static_cast<uint64_t>(truncated)}};
    return {{"_type", "Constant"}, {"value", static_cast<int64_t>(truncated)}};
  }

  if (is_numpy_float_dtype(normalized))
  {
    if (value.is_complex && value.value.imag() != 0.0)
    {
      throw std::runtime_error(
        "TypeError: casting complex literals to float dtype is not supported");
    }
    return {{"_type", "Constant"}, {"value", value.value.real()}};
  }

  if (is_numpy_complex_dtype(normalized))
    return to_json_constant(
      make_complex_scalar(value.value.real(), value.value.imag()));

  throw std::runtime_error("Unsupported dtype value: " + normalized);
}

static nlohmann::json cast_numpy_literal_to_dtype(
  const nlohmann::json &node,
  const std::string &dtype)
{
  if (dtype.empty())
    return node;

  if (!node.is_object() || !node.contains("_type"))
  {
    throw std::runtime_error(
      "TypeError: np.array(..., dtype=...) requires literal numeric elements");
  }

  const std::string node_type = node["_type"].get<std::string>();
  if ((node_type == "List" || node_type == "Tuple") && node.contains("elts"))
  {
    nlohmann::json casted = node;
    casted["elts"] = nlohmann::json::array();
    for (const auto &elt : node["elts"])
      casted["elts"].push_back(cast_numpy_literal_to_dtype(elt, dtype));
    return casted;
  }

  if (is_numpy_string_literal(node))
  {
    const auto parsed =
      numpy_dtype_from_name(normalize_numpy_dtype_name(dtype));
    if (parsed && parsed->kind == numpy_dtypet::kindt::string)
      return node;
    throw std::runtime_error(
      "TypeError: converting a string to a numeric numpy dtype is not "
      "supported");
  }

  scalar_value value;
  numeric_value numeric;
  if (try_extract_scalar_constant(node, value))
    return make_numpy_typed_constant(
      value,
      dtype,
      !value.is_complex && try_extract_numeric_constant(node, numeric) &&
        numeric.is_int);

  throw std::runtime_error(
    "TypeError: np.array(..., dtype=...) requires literal numeric elements");
}

static bool has_complex_leaf(const nlohmann::json &list);

bool numpy_literal_call_is_complex(const nlohmann::json &call)
{
  return !call["args"].empty() && has_complex_leaf(call["args"][0]);
}

nlohmann::json
numpy_literal_with_dtype(const nlohmann::json &call, const nlohmann::json &ast)
{
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", "") == "dtype")
      return cast_numpy_literal_to_dtype(
        call["args"][0], extract_numpy_dtype_name(kw["value"], ast));
  return call["args"][0];
}

static nlohmann::json cast_numpy_linspace_literal_to_dtype(
  const nlohmann::json &node,
  const std::string &dtype)
{
  if (!is_numpy_integer_dtype(dtype))
    return cast_numpy_literal_to_dtype(node, dtype);

  if (!node.is_object() || !node.contains("_type"))
  {
    throw std::runtime_error(
      "TypeError: np.array(..., dtype=...) requires literal numeric elements");
  }

  const std::string node_type = node["_type"].get<std::string>();
  if ((node_type == "List" || node_type == "Tuple") && node.contains("elts"))
  {
    nlohmann::json casted = node;
    casted["elts"] = nlohmann::json::array();
    for (const auto &elt : node["elts"])
      casted["elts"].push_back(
        cast_numpy_linspace_literal_to_dtype(elt, dtype));
    return casted;
  }

  scalar_value value;
  if (try_extract_scalar_constant(node, value))
    return make_numpy_typed_constant(
      make_real_scalar(std::floor(value.value.real())), dtype);

  throw std::runtime_error(
    "TypeError: np.array(..., dtype=...) requires literal numeric elements");
}

static nlohmann::json
make_numpy_linspace_constant(double value, const std::string &dtype)
{
  nlohmann::json out;
  out["_type"] = "Constant";
  out["value"] = is_numpy_integer_dtype(dtype) ? std::floor(value) : value;
  return out;
}

// The extents of a literal fill, outermost first; nullopt unless every leaf is
// a literal number, which reading once per element cannot evaluate twice.
static std::optional<std::vector<std::size_t>>
literal_fill_shape(const nlohmann::json &fill)
{
  if (!is_sequence_literal(fill))
  {
    scalar_value value;
    return try_extract_scalar_constant(fill, value)
             ? std::optional<std::vector<std::size_t>>(
                 std::vector<std::size_t>())
             : std::nullopt;
  }
  std::optional<std::vector<std::size_t>> inner;
  for (const auto &element : fill["elts"])
  {
    auto shape = literal_fill_shape(element);
    if (!shape || (inner && *inner != *shape))
      return std::nullopt;
    inner = std::move(shape);
  }
  std::vector<std::size_t> result = inner.value_or(std::vector<std::size_t>());
  result.insert(result.begin(), fill["elts"].size());
  return result;
}

// The element of the broadcast fill on the trailing axes from @p axis of
// @p dims: NumPy aligns the fill's shape with the last axes, an extent of 1
// repeating along its axis.
static nlohmann::json broadcast_fill_axis(
  const std::vector<std::size_t> &dims,
  std::size_t axis,
  const std::vector<std::size_t> &fill_shape,
  const nlohmann::json &fill)
{
  if (axis == dims.size())
    return fill;
  const std::size_t remaining = dims.size() - axis;
  const bool fill_has_axis = fill_shape.size() >= remaining;
  nlohmann::json list = {{"_type", "List"}, {"elts", nlohmann::json::array()}};
  for (std::size_t i = 0; i < dims[axis]; ++i)
  {
    const bool repeats = !fill_has_axis || fill["elts"].size() == 1;
    const nlohmann::json &row =
      !fill_has_axis ? fill : fill["elts"][repeats ? 0 : i];
    std::vector<std::size_t> row_shape = fill_shape;
    if (fill_has_axis)
      row_shape.erase(row_shape.begin());
    list["elts"].push_back(broadcast_fill_axis(dims, axis + 1, row_shape, row));
  }
  return list;
}

// The axes of a fill above the array's rank, which NumPy drops when of size 1.
static std::size_t dropped_fill_axes(
  const std::vector<std::size_t> &shape,
  const std::vector<std::size_t> &dims)
{
  const std::size_t dropped =
    shape.size() > dims.size() ? shape.size() - dims.size() : 0;
  bool fits =
    std::all_of(shape.begin(), shape.begin() + dropped, [](std::size_t extent) {
      return extent == 1;
    });
  for (std::size_t i = 1; fits && i <= shape.size() - dropped; ++i)
  {
    const std::size_t extent = shape[shape.size() - i];
    fits = extent == 1 || extent == dims[dims.size() - i];
  }
  if (!fits)
    throw std::runtime_error(
      "ValueError: could not broadcast numpy.full() fill into the array shape");
  return dropped;
}

static nlohmann::json broadcast_full_fill(
  const std::vector<std::size_t> &dims,
  const std::vector<std::size_t> &fill_shape,
  const nlohmann::json &fill)
{
  const std::size_t dropped = dropped_fill_axes(fill_shape, dims);
  const nlohmann::json *kept = &fill;
  for (std::size_t axis = 0; axis < dropped; ++axis)
    kept = &(*kept)["elts"][0];
  const std::vector<std::size_t> kept_shape(
    fill_shape.begin() + dropped, fill_shape.end());
  return broadcast_fill_axis(dims, 0, kept_shape, *kept);
}

std::optional<numpy_dtypet> numpy_call_expr::runtime_fill_dtype() const
{
  const auto dtype = numpy_dtype_from_name(get_dtype());
  if (
    dtype && (dtype->kind == numpy_dtypet::kindt::complex ||
              dtype->kind == numpy_dtypet::kindt::string))
    throw std::runtime_error(
      "TypeError: numpy.full() with a complex or string dtype= and a "
      "non-literal fill value is not supported");
  return dtype;
}

static void reject_array_fill_dtype(const std::optional<numpy_dtypet> &dtype)
{
  if (
    dtype && (dtype->kind == numpy_dtypet::kindt::string ||
              dtype->kind == numpy_dtypet::kindt::complex))
    throw std::runtime_error(
      "TypeError: numpy.full() of an array fill with a string or complex "
      "dtype= is not supported");
}

static void advance_row_major_index(
  std::vector<std::size_t> &index,
  const std::vector<std::size_t> &dims)
{
  for (std::size_t axis = index.size(); axis-- > 0;)
  {
    if (++index[axis] < dims[axis])
      break;
    index[axis] = 0;
  }
}

// A fill computed as an array: bound once, then each cell of the shape reads
// the element broadcasting gives it, cast to dtype=.
std::optional<exprt> numpy_call_expr::full_of_array_fill(
  const std::vector<std::size_t> &dims,
  const nlohmann::json &fill_node)
{
  const std::string kind = fill_node.value("_type", "");
  const bool constructed =
    kind == "Call" && fill_node["func"].value("attr", "") == "array";
  if (kind != "Name" && !constructed)
    return std::nullopt;
  const nlohmann::json fill =
    constructed ? converter_.bind_to_fresh_name(fill_node, "ESBMC_full_fill_")
                : fill_node;
  const typet type = converter_.ns.follow(converter_.get_expr(fill).type());
  const typet leaf = type_utils::array_scalar_type(type);
  if (!type.is_array() || type_utils::is_char_storage(leaf))
    return std::nullopt;
  const auto extents = type_handler_.get_array_type_shape(type);
  const std::vector<std::size_t> shape(extents.begin(), extents.end());
  const std::size_t dropped = dropped_fill_axes(shape, dims);
  const std::size_t skipped = dims.size() - (shape.size() - dropped);
  const auto dtype = numpy_dtype_from_name(get_dtype());
  reject_array_fill_dtype(dtype);
  const typet element = dtype ? dtype->element_type() : leaf;
  std::vector<exprt> cells;
  std::vector<std::size_t> index(dims.size(), 0);
  std::size_t count = 1;
  for (const std::size_t extent : dims)
    count *= extent;
  for (; count > 0; --count)
  {
    exprt read = converter_.get_expr(fill);
    for (std::size_t axis = 0; axis < shape.size(); ++axis)
      read = index_exprt(
        read,
        from_integer(
          shape[axis] == 1 ? 0 : index[skipped + axis - dropped], size_type()),
        read.type().subtype());
    cells.push_back(
      read.type() == element ? read : typecast_exprt(read, element));
    advance_row_major_index(index, dims);
  }
  return converter_.materialize_numpy_elements(call_, dims, cells, element);
}

exprt numpy_call_expr::full_of_literal_array(
  const std::vector<std::size_t> &dims,
  const nlohmann::json &fill)
{
  const auto fill_shape = literal_fill_shape(fill);
  if (!fill_shape)
    throw std::runtime_error(
      "TypeError: numpy.full() with an array fill value is not supported");
  const nlohmann::json list = broadcast_full_fill(dims, *fill_shape, fill);
  const bool any_float = list.dump().find('.') != std::string::npos;
  return literal_constructor_expr(apply_constructor_dtype(
    get_dtype().empty() && any_float
      ? cast_numpy_literal_to_dtype(list, "float64")
      : list));
}

// np.full with a fill that is not one literal number: a literal array is
// broadcast over the shape, and a fill computed at run time is evaluated once,
// into a temporary every element then holds, cast to dtype=.
exprt numpy_call_expr::full_of_runtime_fill(
  const std::vector<std::size_t> &dims)
{
  const nlohmann::json &fill_node = call_["args"][1];
  if (is_sequence_literal(fill_node))
    return full_of_literal_array(dims, fill_node);
  if (const auto array = full_of_array_fill(dims, fill_node))
    return *array;
  const auto dtype = runtime_fill_dtype();
  const exprt fill = converter_.get_expr(fill_node);
  const typet type = fill.type();
  const type2tc kind = scalar_probe_type(type);
  if (!type_utils::is_number_type(kind))
    throw std::runtime_error(
      "TypeError: numpy.full() with a non-literal fill value that is not a "
      "number is not supported");
  const locationt location = converter_.get_location_from_decl(call_);
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$full_fill$", type, exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = location;
  converter_.current_block->copy_to_operands(decl);
  if (fill.id() == "code" && fill.get("statement") == "function_call")
  {
    code_function_callt call = to_code_function_call(to_code(fill));
    call.lhs() = symbol_expr(tmp);
    converter_.current_block->copy_to_operands(call);
  }
  else
  {
    code_assignt assign(symbol_expr(tmp), fill);
    assign.location() = location;
    converter_.current_block->copy_to_operands(assign);
  }
  const typet element = dtype ? dtype->element_type() : type;
  typet shape = element;
  for (auto dim = dims.rbegin(); dim != dims.rend(); ++dim)
    shape = type_handler_.build_array(shape, *dim);
  if (is_signedbv_type(kind) && dtype)
    converter_.raise_if_outside_numpy_integer(
      symbol_expr(tmp), element, shape, location);
  const exprt read = symbol_expr(tmp);
  const exprt value = filled_array(
    shape, element == type ? read : exprt(typecast_exprt(read, element)));
  symbolt &literal =
    converter_.create_tmp_symbol(call_, "$compound-literal$", shape, value);
  code_declt literal_decl(symbol_expr(literal));
  literal_decl.operands().push_back(value);
  converter_.current_block->copy_to_operands(literal_decl);
  return retype_current_lhs_and_return(converter_, symbol_expr(literal));
}

nlohmann::json numpy_call_expr::linspace_literal(
  const nlohmann::json &start_node,
  const nlohmann::json &stop_node,
  const nlohmann::json &num_node) const
{
  for (const char *unsupported : {"axis", "device"})
    if (find_keyword_arg(unsupported))
      throw std::runtime_error(
        std::string("TypeError: numpy.linspace() ") + unsupported +
        "= is not supported");
  const nlohmann::json *retstep = find_keyword_arg("retstep");
  if (retstep && retstep->value("value", nlohmann::json()) != false)
    throw std::runtime_error(
      "TypeError: numpy.linspace(retstep=True) is supported only unpacked "
      "into two names");
  numeric_value start;
  numeric_value stop;
  if (
    !try_extract_numeric_constant(start_node, start) ||
    !try_extract_numeric_constant(stop_node, stop))
    throw std::runtime_error(
      "TypeError: numpy.linspace() requires constant numeric start and stop");
  const std::string dtype = get_dtype();
  nlohmann::json list = {{"_type", "List"}, {"elts", nlohmann::json::array()}};
  for (double point : linspace_points(
         to_double(start),
         to_double(stop),
         linspace_num(num_node),
         linspace_endpoint(call_)))
    list["elts"].push_back(make_numpy_linspace_constant(point, dtype));
  return list;
}

bool numpy_call_expr::is_math_function() const
{
  static const std::unordered_set<std::string> functions = {
    "add",       "subtract", "multiply", "divide",  "power", "ceil",
    "floor",     "fabs",     "sin",      "cos",     "exp",   "fmod",
    "sqrt",      "fmin",     "fmax",     "trunc",   "round", "arccos",
    "arcsin",    "copysign", "arctan",   "tan",     "log",   "log2",
    "log10",     "sinh",     "cosh",     "tanh",    "rint",  "remainder",
    "nextafter", "modf",     "frexp",    "isclose", "dot",   "transpose",
    "det",       "matmul",   "inv",      "solve",   "norm",  "eig",
    "eigvals",   "svd",      "real",     "imag",    "conj",  "conjugate",
    "angle",     "abs"};
  return functions.count(function_id_.get_function()) != 0;
}

std::string numpy_call_expr::get_dtype() const
{
  if (call_.contains("keywords"))
  {
    for (const auto &kw : call_["keywords"])
    {
      if (kw["_type"] == "keyword" && kw["arg"] == "dtype")
        return extract_numpy_dtype_name(kw["value"], converter_.ast());
    }
  }
  return {};
}

size_t numpy_call_expr::get_dtype_size() const
{
  const std::string dtype = get_dtype();
  if (dtype.empty() || dtype == "bool" || is_numpy_complex_dtype(dtype))
    return 0;
  const auto parsed = numpy_dtype_from_name(dtype);
  if (!parsed || parsed->kind == numpy_dtypet::kindt::string)
    throw std::runtime_error("Unsupported dtype value: " + dtype);
  return parsed->bits;
}

size_t count_effective_bits(const std::string &binary)
{
  size_t first_one = binary.find('1');
  if (first_one == std::string::npos)
    return 1;
  return binary.size() - first_one;
}

// Any double within `radius` of `exact`, the result a LAPACK routine may
// return; `exact` itself when nothing rounds, and any double at all when the
// radius is not finite.
exprt numpy_call_expr::lapack_value(double exact, double radius)
{
  const exprt value = from_double(exact, double_type());
  if (radius == 0.0 || (std::isfinite(radius) && !std::isfinite(exact)))
    return value;
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$lapack$", value.type(), exprt());
  const exprt result = symbol_expr(tmp);
  const locationt location = converter_.get_location_from_decl(call_);
  code_declt decl(result);
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt assign(result, side_effect_expr_nondett(value.type()));
  assign.location() = location;
  converter_.add_instruction(assign);
  if (!std::isfinite(radius))
    return result;
  const exprt low = from_double(exact - radius, double_type());
  const exprt high = from_double(exact + radius, double_type());
  code_assumet within(and_exprt(
    binary_relation_exprt(result, ">=", low),
    binary_relation_exprt(result, "<=", high)));
  within.location() = location;
  converter_.add_instruction(within);
  return result;
}

exprt numpy_call_expr::lapack_vector(
  const std::vector<double> &exact,
  double radius)
{
  std::vector<exprt> values;
  for (double value : exact)
    values.push_back(lapack_value(value, radius));
  const typet element = values.front().type();
  exprt array(
    "array", array_typet(element, from_integer(values.size(), size_type())));
  for (const exprt &value : values)
    array.copy_to_operands(value);
  return array;
}

exprt numpy_call_expr::lapack_matrix(
  const std::vector<std::vector<double>> &exact,
  double radius)
{
  std::vector<exprt> rows;
  for (const auto &row : exact)
    rows.push_back(lapack_vector(row, radius));
  exprt array(
    "array",
    array_typet(rows.front().type(), from_integer(rows.size(), size_type())));
  for (const exprt &row : rows)
    array.copy_to_operands(row);
  return array;
}

namespace
{
// The exception NumPy raises for an operand's shape before LAPACK runs.
struct linalg_fault
{
  std::string type, message;
};
} // namespace

static linalg_fault rank_fault(std::size_t rank)
{
  return {
    "LinAlgError",
    std::to_string(rank) +
      "-dimensional array given. Array must be at least two-dimensional"};
}

static std::optional<linalg_fault>
shape_fault(const std::vector<int> &shape, bool square)
{
  if (shape.size() < 2)
    return rank_fault(shape.size());
  if (square && shape[0] != shape[1])
    return linalg_fault{
      "LinAlgError", "Last 2 dimensions of the array must be square"};
  return std::nullopt;
}

static bool is_list_literal(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  return (kind == "List" || kind == "Tuple") && node.contains("elts");
}

// The shape fault of a literal operand: a scalar, a flat list, rows of
// different lengths (np.array's ValueError), or rows that are not square.
// Elements that are neither literals nor constants, and calls whose effects
// must happen before the fault, leave it to the run-time route.
static std::optional<linalg_fault>
literal_fault(const nlohmann::json &arg, bool square)
{
  if (json_utils::ast_contains_call(arg))
    return std::nullopt;
  scalar_value scalar;
  if (try_extract_scalar_constant(arg, scalar))
    return rank_fault(0);
  if (!is_list_literal(arg))
    return std::nullopt;
  const nlohmann::json &rows = arg["elts"];
  std::size_t lists = 0, scalars = 0;
  for (const auto &row : rows)
  {
    lists += is_list_literal(row);
    scalars += try_extract_scalar_constant(row, scalar);
  }
  if (lists + scalars != rows.size())
    return std::nullopt;
  if (lists == 0)
    return rank_fault(1);
  for (const auto &row : rows)
    if (!is_list_literal(row) || row["elts"].size() != rows[0]["elts"].size())
      return linalg_fault{
        "ValueError",
        "setting an array element with a sequence. The requested array has "
        "an inhomogeneous shape after 1 dimensions. The detected shape was (" +
          std::to_string(rows.size()) + ",) + inhomogeneous part."};
  return shape_fault(
    {static_cast<int>(rows.size()), static_cast<int>(rows[0]["elts"].size())},
    square);
}

// The literal a numpy.linalg operand stands for: the list of np.array(list)
// or of a constructor such as np.eye(3).
void numpy_call_expr::unwrap_linalg_operand(nlohmann::json &arg) const
{
  if (arg.value("_type", "") != "Call")
    return;
  const nlohmann::json &func = arg["func"];
  if (
    (func.value("id", "") == "array" || func.value("attr", "") == "array") &&
    !arg["args"].empty())
  {
    arg = nlohmann::json(arg["args"][0]);
    return;
  }
  if (
    std::optional<nlohmann::json> literal =
      materialize_numpy_constructor_array(arg, converter_.ast()))
    arg = *literal;
}

static bool is_diagonal(const std::vector<std::vector<double>> &m)
{
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = 0; j < m.size(); ++j)
      if (i != j && m[i][j] != 0.0)
        return false;
  return true;
}

static bool is_triangular(const std::vector<std::vector<double>> &m)
{
  bool upper = true, lower = true;
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = 0; j < m.size(); ++j)
    {
      upper = upper && (i <= j || m[i][j] == 0.0);
      lower = lower && (i >= j || m[i][j] == 0.0);
    }
  return upper || lower;
}

static double frobenius_norm(const std::vector<std::vector<double>> &m)
{
  double sum = 0.0;
  for (const auto &row : m)
    for (double value : row)
      sum += value * value;
  return std::sqrt(sum);
}

exprt numpy_call_expr::nondet_bool()
{
  return nondet_value(bool_type(), "$order$");
}

exprt numpy_call_expr::nondet_value(const typet &type, const std::string &name)
{
  symbolt &tmp = converter_.create_tmp_symbol(call_, name, type, exprt());
  const exprt value = symbol_expr(tmp);
  code_declt decl(value);
  decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(decl);
  code_assignt assign(value, side_effect_expr_nondett(type));
  assign.location() = decl.location();
  converter_.add_instruction(assign);
  return value;
}

namespace
{
// A factor of a product: any value within `radius` of `center`.
struct box_factor
{
  double center, radius;
};
} // namespace

// An upper bound on |sum of the products - target| for every choice of the
// factors in their boxes, evaluated in doubles: the products' spread from
// their centres, plus the rounding of each product and sum.
static double
implied_bound(const std::vector<std::vector<box_factor>> &terms, double target)
{
  long double residual = -static_cast<long double>(target), spread = 0,
              magnitude = std::fabs(static_cast<long double>(target));
  for (const auto &term : terms)
  {
    long double centre = 1, high = 1;
    for (const box_factor &f : term)
    {
      centre *= f.center;
      high *= std::fabs(static_cast<long double>(f.center)) + f.radius;
    }
    residual += centre;
    spread += high - std::fabs(centre);
    magnitude += high;
  }
  return static_cast<double>(
    2 * (std::fabs(residual) + spread + 8 * DBL_EPSILON * magnitude) + 1e-300L);
}

static eigen_bounds widest(const eigen_bounds &a, const eigen_bounds &b)
{
  return {std::max(a.residual, b.residual), std::max(a.norm, b.norm)};
}

static dense_spectrum::complex_vector as_complex(const std::vector<double> &v)
{
  return dense_spectrum::complex_vector(v.begin(), v.end());
}

// Bounds on the complex residual and norm relations of (lambda, v) for
// every value in their boxes: A v - lambda v has real part
// sum_j a_ij re_j - lr re_i + li im_i and imaginary part
// sum_j a_ij im_j - lr im_i - li re_i, and its magnitude is at most the sum
// of theirs.
static eigen_bounds pair_bounds(
  const dense_spectrum::complex_matrix &m,
  std::complex<double> lambda,
  double value_radius,
  const dense_spectrum::complex_vector &v,
  double vector_radius)
{
  const double lr = lambda.real(), li = lambda.imag();
  const double r = vector_radius;
  eigen_bounds bounds{0.0, 0.0};
  std::vector<std::vector<box_factor>> squares;
  for (std::size_t i = 0; i < m.size(); ++i)
  {
    std::vector<std::vector<box_factor>> re, im;
    for (std::size_t j = 0; j < m.size(); ++j)
    {
      const double ar = m[i][j].real(), ai = m[i][j].imag();
      re.push_back({{ar, 0.0}, {v[j].real(), r}});
      re.push_back({{-ai, 0.0}, {v[j].imag(), r}});
      im.push_back({{ar, 0.0}, {v[j].imag(), r}});
      im.push_back({{ai, 0.0}, {v[j].real(), r}});
    }
    re.push_back({{-lr, value_radius}, {v[i].real(), r}});
    re.push_back({{li, value_radius}, {v[i].imag(), r}});
    im.push_back({{-lr, value_radius}, {v[i].imag(), r}});
    im.push_back({{-li, value_radius}, {v[i].real(), r}});
    bounds.residual = std::max(
      bounds.residual, implied_bound(re, 0.0) + implied_bound(im, 0.0));
    squares.push_back({{v[i].real(), r}, {v[i].real(), r}});
    squares.push_back({{v[i].imag(), r}, {v[i].imag(), r}});
  }
  bounds.norm = implied_bound(squares, 1.0);
  return bounds;
}

static dense_spectrum::complex_matrix
as_complex_matrix(const std::vector<std::vector<double>> &m)
{
  dense_spectrum::complex_matrix out;
  for (const auto &row : m)
    out.emplace_back(row.begin(), row.end());
  return out;
}

static eigen_bounds pair_bounds(
  const std::vector<std::vector<double>> &m,
  std::complex<double> lambda,
  double value_radius,
  const dense_spectrum::complex_vector &v,
  double vector_radius)
{
  return pair_bounds(
    as_complex_matrix(m), lambda, value_radius, v, vector_radius);
}

static exprt conjugate(const exprt &z);

// How far LAPACK may round the eigenvalues of a 2x2 matrix that is not
// diagonal: a triangular one keeps its diagonal exactly, and close
// eigenvalues of one that is not symmetric are ill-conditioned (the error
// grows as norm^2 / separation, up to sqrt(eps) * norm).
static double
eigenvalue_radius(const std::vector<std::vector<double>> &m, double square)
{
  if (m[0][1] == 0.0 || m[1][0] == 0.0)
    return 0.0;
  const double norm = frobenius_norm(m);
  if (m[0][1] == m[1][0])
    return 1e-12 * norm;
  const double separation = 2 * std::sqrt(std::fabs(square));
  if (separation == 0)
    return 1e-6 * norm;
  return std::min(1e-12 * norm * (1 + norm / separation), 1e-6 * norm);
}

// `values` in an order chosen nondeterministically: LAPACK's balancing may
// permute a triangular matrix's eigenvalues.
std::vector<exprt>
numpy_call_expr::in_any_order(const std::vector<exprt> &values)
{
  const std::size_t n = values.size();
  std::vector<exprt> ordered;
  for (const exprt &slot : permutation_slots(n))
  {
    exprt chosen = values.back();
    for (std::size_t i = n - 1; i-- > 0;)
      chosen = if_exprt(
        equality_exprt(slot, from_integer(i, size_type())), values[i], chosen);
    ordered.push_back(chosen);
  }
  return ordered;
}

// The eigenvalues of a 2x2 matrix that is not diagonal: a real pair in
// either order, or a complex pair with the positive imaginary part first.
std::vector<exprt>
numpy_call_expr::eigenvalue_pair(const std::vector<std::vector<double>> &m)
{
  const double a = m[0][0], b = m[0][1], c = m[1][0], d = m[1][1];
  const bool triangular = b == 0.0 || c == 0.0;
  const double mid = (a + d) / 2, half = (a - d) / 2;
  const double square = half * half + b * c;
  const double radius = eigenvalue_radius(m, square);
  const double imag_radius = b == c ? 0.0 : radius;
  std::vector<std::pair<double, double>> pair;
  if (triangular)
    pair = {{a, 0.0}, {d, 0.0}};
  else if (square >= 0)
    pair = {{mid + std::sqrt(square), 0.0}, {mid - std::sqrt(square), 0.0}};
  else
    pair = {{mid, std::sqrt(-square)}, {mid, -std::sqrt(-square)}};
  std::vector<exprt> both;
  for (const auto &[re, im] : pair)
    both.push_back(
      make_complex(lapack_value(re, radius), lapack_value(im, imag_radius)));
  // LAPACK's dlanv2 returns a complex pair as exact conjugates.
  if (square < 0 && !triangular)
    return {both[0], conjugate(both[0])};
  const exprt swap = nondet_bool();
  return {if_exprt(swap, both[1], both[0]), if_exprt(swap, both[0], both[1])};
}

static bool is_symmetric(const std::vector<std::vector<double>> &m)
{
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = 0; j < i; ++j)
      if (m[i][j] != m[j][i])
        return false;
  return true;
}

// Whether dense_spectrum bounds each eigenvalue of m on its own (and, for
// eig, each eigenvector), which it does while they are well separated.
static bool has_separated_spectrum(
  const std::string &function,
  const std::vector<std::vector<double>> &m)
{
  try
  {
    if (dense_spectrum::has_real_spectrum(m))
      dense_spectrum::real_eigen_system(function, m);
    else
      dense_spectrum::complex_eigen_system_of(function, m);
    return true;
  }
  catch (const std::runtime_error &)
  {
    return false;
  }
}

// NumPy returns complex eigenvalues, from LAPACK's dgeev: a diagonal matrix
// keeps its entries, in order, and a triangular one has its diagonal in
// some order.
exprt numpy_call_expr::eigenvalues(const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  for (const auto &row : m)
    if (row.size() != n)
      throw std::runtime_error(
        "TypeError: numpy.linalg.eigvals requires a square 2D matrix");
  if (n > max_linalg_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg.eigvals supports only matrices up to " +
      std::to_string(max_linalg_order) + "x" +
      std::to_string(max_linalg_order));
  std::vector<exprt> values;
  if (n == 2 && !is_diagonal(m))
    values = eigenvalue_pair(m);
  else if (is_triangular(m))
  {
    for (std::size_t i = 0; i < n; ++i)
      values.push_back(
        make_complex(lapack_value(m[i][i], 0.0), lapack_value(0.0, 0.0)));
    if (!is_diagonal(m))
      values = in_any_order(values);
  }
  else if (is_symmetric(m))
    values = symmetric_eigenvalues(m);
  else if (!has_separated_spectrum("eigvals", m))
    values = squared_eigenvalues(
      dense_spectrum::eigenvalue_squares_of("eigvals", m),
      permutation_slots(n));
  else if (!dense_spectrum::has_real_spectrum(m))
    return complex_spectrum(m, false);
  else
    values = dense_eigenvalues(m);
  exprt array(
    "array",
    array_typet(get_complex_struct_type(), from_integer(n, size_type())));
  for (const exprt &value : values)
    array.copy_to_operands(value);
  return array;
}

static std::size_t require_square(const std::vector<std::vector<double>> &m)
{
  for (const auto &row : m)
    if (row.size() != m.size())
      throw std::runtime_error(
        "numpy.linalg.LinAlgError: Last 2 dimensions of the array must be "
        "square");
  return m.size();
}

static exprt negate_double(const exprt &value)
{
  expr2tc value2;
  migrate_expr(value, value2);
  return migrate_expr_back(neg2tc(migrate_type(double_type()), value2));
}

// A unit eigenvector of a 2x2 matrix for `lambda`: the larger of the two
// null-space directions of A - lambda I, which keeps it accurate.
static std::vector<double>
unit_eigenvector_2x2(const std::vector<std::vector<double>> &m, double lambda)
{
  const std::vector<double> p = {m[0][1], lambda - m[0][0]};
  const std::vector<double> q = {lambda - m[1][1], m[1][0]};
  const std::vector<double> &u =
    std::hypot(p[0], p[1]) >= std::hypot(q[0], q[1]) ? p : q;
  const double length = std::hypot(u[0], u[1]);
  return {u[0] / length, u[1] / length};
}

static std::vector<exprt>
signed_by(const exprt &flip, const std::vector<exprt> &v)
{
  std::vector<exprt> column;
  for (const exprt &value : v)
    column.push_back(if_exprt(flip, negate_double(value), value));
  return column;
}

static std::vector<exprt> constant_row(const std::vector<double> &row)
{
  std::vector<exprt> values;
  for (double value : row)
    values.push_back(from_double(value, double_type()));
  return values;
}

// `v` or -v, as LAPACK's eigenvectors have an arbitrary sign.
std::vector<exprt> numpy_call_expr::with_any_sign(const std::vector<exprt> &v)
{
  return signed_by(nondet_bool(), v);
}

// A column of `lapack_value`s around `exact`, with an arbitrary sign as
// LAPACK's eigenvectors have.
std::vector<exprt>
numpy_call_expr::signed_column(const std::vector<double> &exact, double radius)
{
  const exprt flip = nondet_bool();
  std::vector<exprt> column;
  for (double value : exact)
  {
    const exprt bounded = lapack_value(value, radius);
    column.push_back(if_exprt(flip, negate_double(bounded), bounded));
  }
  return column;
}

// The real eigenvalues of a 2x2 matrix that is not diagonal, each paired
// with its unit eigenvector, in either order. The eigenvectors are as
// accurate as the gap between the eigenvalues allows.
void numpy_call_expr::eigen_pair_2x2(
  const std::vector<std::vector<double>> &m,
  std::vector<exprt> &values,
  std::vector<std::vector<exprt>> &columns,
  eigen_bounds &bounds)
{
  const double a = m[0][0], b = m[0][1], c = m[1][0], d = m[1][1];
  const double mid = (a + d) / 2, half = (a - d) / 2;
  const double square = half * half + b * c;
  if (square < 0)
    throw std::runtime_error(
      "TypeError: numpy.linalg.eig of a matrix with complex eigenvalues is "
      "not supported");
  if (square == 0)
    throw std::runtime_error(
      "TypeError: numpy.linalg.eig of a non-diagonal matrix with a repeated "
      "eigenvalue is not supported");
  const bool triangular = b == 0.0 || c == 0.0;
  const std::vector<double> lambdas =
    triangular
      ? std::vector<double>{a, d}
      : std::vector<double>{mid + std::sqrt(square), mid - std::sqrt(square)};
  const double norm = frobenius_norm(m);
  const double gap = std::fabs(lambdas[0] - lambdas[1]);
  const double vector_radius = 1e-12 * (1 + norm / gap);
  std::vector<exprt> found_values;
  std::vector<std::vector<exprt>> found_columns;
  const double value_radius = eigenvalue_radius(m, square);
  bounds = {0.0, 0.0};
  for (double lambda : lambdas)
  {
    const std::vector<double> v = unit_eigenvector_2x2(m, lambda);
    found_values.push_back(lapack_value(lambda, value_radius));
    found_columns.push_back(
      signed_column(v, vector_radius < 1 ? vector_radius : INFINITY));
    bounds = widest(
      bounds,
      pair_bounds(
        m,
        {lambda, 0.0},
        value_radius,
        as_complex(v),
        vector_radius < 1 ? vector_radius : INFINITY));
  }
  const exprt swap = nondet_bool();
  for (std::size_t k = 0; k < 2; ++k)
  {
    values.push_back(if_exprt(swap, found_values[1 - k], found_values[k]));
    std::vector<exprt> column;
    for (std::size_t i = 0; i < 2; ++i)
      column.push_back(
        if_exprt(swap, found_columns[1 - k][i], found_columns[k][i]));
    columns.push_back(column);
  }
}

// n distinct slots in [0, n), chosen nondeterministically.
std::vector<exprt> numpy_call_expr::permutation_slots(std::size_t n)
{
  std::vector<exprt> slots;
  exprt::operandst distinct;
  for (std::size_t k = 0; k < n; ++k)
  {
    const exprt slot = nondet_value(size_type(), "$order$");
    distinct.push_back(
      binary_relation_exprt(slot, "<", from_integer(n, size_type())));
    for (const exprt &earlier : slots)
      distinct.push_back(not_exprt(equality_exprt(slot, earlier)));
    slots.push_back(slot);
  }
  code_assumet permutation{and_exprt(distinct)};
  permutation.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(permutation);
  return slots;
}

// The real, distinct eigenvalues of a dense matrix larger than 2x2, each
// within its own condition-scaled radius, in any order.
std::vector<exprt>
numpy_call_expr::dense_eigenvalues(const std::vector<std::vector<double>> &m)
{
  const dense_spectrum::eigen_system system =
    dense_spectrum::real_eigen_system("eigvals", m);
  std::vector<exprt> values;
  for (std::size_t k = 0; k < system.values.size(); ++k)
    values.push_back(make_complex(
      lapack_value(system.values[k], system.value_radius[k]),
      lapack_value(0.0, 0.0)));
  return in_any_order(values);
}

// The eigenvalues of a real matrix too close to repeated for
// dense_eigenvalues: each in the square dense_spectrum certifies for it,
// which keeps their multiplicities, in any order.
std::vector<exprt> numpy_call_expr::squared_eigenvalues(
  const dense_spectrum::eigenvalue_squares &squares,
  const std::vector<exprt> &slots)
{
  std::vector<double> re, im;
  for (const std::complex<double> &center : squares.centers)
  {
    re.push_back(center.real());
    im.push_back(center.imag());
  }
  std::vector<exprt> real_parts, imag_parts;
  for (const exprt &slot : slots)
  {
    real_parts.push_back(selected_box(slot, re, squares.radius));
    imag_parts.push_back(selected_box(slot, im, squares.radius));
  }
  assume_conjugate_pairs(real_parts, imag_parts);
  std::vector<exprt> values;
  for (std::size_t k = 0; k < real_parts.size(); ++k)
    values.push_back(make_complex(real_parts[k], imag_parts[k]));
  return values;
}

// dgeev's order for a real matrix: a complex eigenvalue, its imaginary part
// positive, is followed by its exact conjugate; a real one has a zero
// imaginary part.
void numpy_call_expr::assume_conjugate_pairs(
  const std::vector<exprt> &re,
  const std::vector<exprt> &im)
{
  const std::size_t n = re.size();
  const exprt zero = from_double(0.0, double_type());
  exprt::operandst shape;
  for (std::size_t i = 0; i < n; ++i)
  {
    const exprt above = binary_relation_exprt(im[i], ">", zero);
    const exprt below = binary_relation_exprt(im[i], "<", zero);
    shape.push_back(
      i + 1 < n ? exprt(or_exprt(
                    not_exprt(above),
                    and_exprt(
                      equality_exprt(re[i + 1], re[i]),
                      equality_exprt(im[i + 1], negate_double(im[i])))))
                : exprt(not_exprt(above)));
    shape.push_back(
      i > 0 ? exprt(or_exprt(
                not_exprt(below), binary_relation_exprt(im[i - 1], ">", zero)))
            : exprt(not_exprt(below)));
  }
  code_assumet pairs{and_exprt(shape)};
  pairs.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(pairs);
}

static double symmetric_value_radius(const std::vector<std::vector<double>> &m)
{
  return 2e-12 * frobenius_norm(m);
}

// The first and last index of the run of ascending `values`, each within
// `width` of the next, that holds values[k].
static std::pair<std::size_t, std::size_t>
chain_of(const std::vector<double> &values, std::size_t k, double width)
{
  std::size_t first = k, last = k;
  while (first > 0 && values[first] - values[first - 1] <= width)
    --first;
  while (last + 1 < values.size() && values[last + 1] - values[last] <= width)
    ++last;
  return {first, last};
}

// The eigenvalues of a symmetric matrix, in any order. LAPACK's dgeev
// returns those of a matrix within 1e-12 ||A|| of it, and as A is normal
// each lies within that radius r of one of A's (Bauer-Fike), however close
// two of A's are; the discs of a cluster of A's eigenvalues (discs that
// overlap) hold as many of LAPACK's. So each is within r plus its cluster's
// spread of its computed value, and only an eigenvalue alone in its disc is
// sure to be real (a complex one would come with its conjugate).
std::vector<exprt> numpy_call_expr::symmetric_eigenvalues(
  const std::vector<std::vector<double>> &m)
{
  const std::vector<double> exact = dense_spectrum::symmetric_eigenvalues(m);
  const double r = symmetric_value_radius(m);
  std::vector<exprt> values;
  for (std::size_t k = 0; k < exact.size(); ++k)
  {
    const auto [first, last] = chain_of(exact, k, 2 * r);
    values.push_back(make_complex(
      lapack_value(exact[k], r + exact[last] - exact[first]),
      lapack_value(0.0, first == last ? 0.0 : r)));
  }
  return in_any_order(values);
}

// `(values, vectors)` as a Python tuple of two arrays.
exprt numpy_call_expr::linalg_tuple(const std::vector<exprt> &parts)
{
  std::vector<typet> types;
  std::vector<expr2tc> members;
  for (const exprt &part : parts)
  {
    const exprt symbol = part.id() == "symbol" ? part : stored(part);
    types.push_back(part.type());
    expr2tc member;
    migrate_expr(symbol, member);
    members.push_back(member);
  }
  const struct_typet type =
    converter_.get_tuple_handler().create_tuple_struct_type(types);
  return migrate_expr_back(constant_struct2tc(migrate_type(type), members));
}

// A temporary holding `value`, which the relations over a result read as
// the program does.
exprt numpy_call_expr::stored(const exprt &value)
{
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$linalg$", value.type(), exprt());
  const exprt symbol = symbol_expr(tmp);
  code_declt decl(symbol);
  decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(decl);
  code_assignt assign(symbol, value);
  assign.location() = decl.location();
  converter_.add_instruction(assign);
  return symbol;
}

static exprt double_array(const std::vector<exprt> &values)
{
  const typet element = values.front().type();
  exprt array(
    "array", array_typet(element, from_integer(values.size(), size_type())));
  for (const exprt &value : values)
    array.copy_to_operands(value);
  return array;
}

static std::vector<std::vector<exprt>>
constant_matrix_entries(const std::vector<std::vector<double>> &m)
{
  std::vector<std::vector<exprt>> entries;
  for (const auto &row : m)
    entries.push_back(constant_row(row));
  return entries;
}

// The relations a constant matrix's eigenvectors satisfy at every point of
// their boxes, unless a bound is not finite.
static std::optional<eigen_relation> literal_relation(const eigen_bounds &b)
{
  if (!std::isfinite(b.residual) || !std::isfinite(b.norm))
    return std::nullopt;
  return eigen_relation{
    from_double(b.residual, double_type()),
    from_double(b.norm, double_type()),
    false_exprt()};
}

// A complex128 array of `values`.
static exprt complex_array(const std::vector<exprt> &values)
{
  exprt array(
    "array",
    array_typet(
      get_complex_struct_type(), from_integer(values.size(), size_type())));
  for (const exprt &value : values)
    array.copy_to_operands(value);
  return array;
}

// The complex128 matrix whose columns are `columns`.
static exprt complex_columns(const std::vector<std::vector<exprt>> &columns)
{
  std::vector<exprt> rows;
  for (std::size_t i = 0; i < columns.size(); ++i)
  {
    std::vector<exprt> row;
    for (const auto &column : columns)
      row.push_back(column[i]);
    rows.push_back(complex_array(row));
  }
  return double_array(rows);
}

// Twice the distance from an eigenvalue beyond which clustered_eigen_pairs
// keeps the eigenvalue's vector orthogonal to another eigenvalue's.
static double close_width(const std::vector<std::vector<double>> &m)
{
  return 2.5e-6 * m.size() * frobenius_norm(m);
}

// Whether m is a symmetric matrix larger than 2x2, not diagonal, whose
// eigenvalues are too close for dense_spectrum to bound eigenvectors.
static bool has_symmetric_cluster(const std::vector<std::vector<double>> &m)
{
  if (m.size() < 3 || is_diagonal(m) || !is_symmetric(m))
    return false;
  try
  {
    dense_spectrum::real_eigen_system("eig", m);
    return false;
  }
  catch (const std::runtime_error &)
  {
    return true;
  }
}

// A diagonal matrix's eigenvalues are its entries, in order, with the unit
// vectors.
static void diagonal_eigen_pairs(
  const std::vector<std::vector<double>> &m,
  std::vector<exprt> &values,
  std::vector<std::vector<exprt>> &columns)
{
  const std::size_t n = m.size();
  for (std::size_t j = 0; j < n; ++j)
  {
    values.push_back(from_double(m[j][j], double_type()));
    std::vector<exprt> column;
    for (std::size_t i = 0; i < n; ++i)
      column.push_back(from_double(i == j ? 1.0 : 0.0, double_type()));
    columns.push_back(column);
  }
}

// eig of a real matrix: the eigenvalues, and unit eigenvectors as the columns
// of the second result. A diagonal matrix keeps its entries and the identity,
// as LAPACK's dgeev leaves it.
exprt numpy_call_expr::eigen_decomposition(
  const std::vector<std::vector<double>> &m)
{
  const std::size_t n = require_square(m);
  if (has_symmetric_cluster(m))
    return clustered_eigen_pairs(m);
  if (
    n > 2 && n <= max_linalg_order && !is_diagonal(m) &&
    !has_separated_spectrum("eig", m))
    return squared_eigen_pairs(m);
  if (!is_diagonal(m) && !dense_spectrum::has_real_spectrum(m))
    return complex_spectrum(m, true);
  std::vector<exprt> values;
  std::vector<std::vector<exprt>> columns;
  eigen_bounds bounds{INFINITY, INFINITY};
  if (is_diagonal(m))
    diagonal_eigen_pairs(m, values, columns);
  else if (n == 2)
    eigen_pair_2x2(m, values, columns, bounds);
  else
    dense_eigen_pairs(m, values, columns, bounds);
  const exprt zero = from_double(0.0, double_type());
  std::vector<exprt> complex_values;
  std::vector<std::vector<exprt>> complex_columns_;
  for (std::size_t k = 0; k < n; ++k)
  {
    complex_values.push_back(make_complex(values[k], zero));
    complex_columns_.emplace_back();
    for (const exprt &x : columns[k])
      complex_columns_.back().push_back(make_complex(x, zero));
  }
  return bound_eigen_tuple(
    constant_matrix_entries(m),
    complex_values,
    complex_columns_,
    literal_relation(bounds));
}

namespace
{
// One singular value with its left and right singular vectors.
struct singular_triple
{
  double sigma;
  std::vector<double> u, v;
};
} // namespace

// A diagonal matrix's singular values are its entries' magnitudes in
// descending order, with unit vectors and the entry's sign kept in v.
static std::vector<singular_triple>
diagonal_singular_triples(const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(
    order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      return std::fabs(m[i][i]) > std::fabs(m[j][j]);
    });
  std::vector<singular_triple> triples;
  for (std::size_t k : order)
  {
    std::vector<double> u(n, 0.0), v(n, 0.0);
    u[k] = 1.0;
    v[k] = m[k][k] < 0 ? -1.0 : 1.0;
    triples.push_back({std::fabs(m[k][k]), u, v});
  }
  return triples;
}

// The order of the square matrix svd decomposes, or 0 for a rectangular
// one; neither dimension may exceed max_linalg_order.
static std::size_t svd_order(const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  if (std::max(n, m[0].size()) > max_linalg_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg.svd supports only matrices up to " +
      std::to_string(max_linalg_order) + "x" +
      std::to_string(max_linalg_order));
  return m[0].size() == n ? n : 0;
}

// svd(compute_uv=False): the singular values in descending order. A 2x2
// matrix's come from a formula that keeps the smaller one accurate, a
// diagonal matrix's are its entries' magnitudes, and a larger matrix's are
// within LAPACK's backward error of the extended-precision ones.
exprt numpy_call_expr::singular_values(
  const std::vector<std::vector<double>> &m)
{
  const std::size_t n = svd_order(m);
  std::vector<double> sigma;
  double radius = 1e-12 * frobenius_norm(m);
  if (n == 0)
    sigma = dense_spectrum::singular_values_of(m);
  else if (n == 2)
  {
    const double a = m[0][0], b = m[0][1], c = m[1][0], d = m[1][1];
    const double largest =
      (std::hypot(a + d, c - b) + std::hypot(a - d, b + c)) / 2;
    sigma = {
      largest, largest == 0.0 ? 0.0 : std::fabs(a * d - b * c) / largest};
  }
  else if (is_diagonal(m))
  {
    for (const singular_triple &t : diagonal_singular_triples(m))
      sigma.push_back(t.sigma);
    radius = 0.0;
  }
  else
    sigma = dense_spectrum::singular_values_of(m);
  std::vector<exprt> values;
  for (double value : sigma)
    values.push_back(lapack_value(value, radius));
  assume_singular_order(values);
  return double_array(values);
}

static const typet &array_leaf_type(const typet &t)
{
  return t.is_array() ? array_leaf_type(t.subtype()) : t;
}

// The shape of @p t with double elements.
// A string literal anywhere in a list literal makes NumPy build a string
// array, which no numpy.linalg function takes; one passed to a call, as in
// float("nan"), is not an element.
static bool contains_string_constant(const nlohmann::json &node)
{
  if (!node.is_object() && !node.is_array())
    return false;
  if (node.is_object() && node.value("_type", "") == "Call")
    return false;
  if (
    node.is_object() && node.value("_type", "") == "Constant" &&
    node.contains("value") && node["value"].is_string())
    return true;
  return std::any_of(node.begin(), node.end(), [](const nlohmann::json &child) {
    return contains_string_constant(child);
  });
}

static exprt
select_constant(const exprt &slot, const std::vector<double> &values)
{
  exprt chosen = from_double(values.back(), double_type());
  for (std::size_t i = values.size() - 1; i-- > 0;)
    chosen = if_exprt(
      equality_exprt(slot, from_integer(i, size_type())),
      from_double(values[i], double_type()),
      chosen);
  return chosen;
}

// Any double within `radius` of the value `slot` selects.
exprt numpy_call_expr::selected_box(
  const exprt &slot,
  const std::vector<double> &exacts,
  double radius)
{
  return selected_box(slot, exacts, std::vector<double>(exacts.size(), radius));
}

// Any double within radii[k] of exacts[k], k the value of `slot`.
exprt numpy_call_expr::selected_box(
  const exprt &slot,
  const std::vector<double> &exacts,
  const std::vector<double> &radii)
{
  std::vector<double> lows, highs;
  for (std::size_t k = 0; k < exacts.size(); ++k)
  {
    lows.push_back(exacts[k] - radii[k]);
    highs.push_back(exacts[k] + radii[k]);
  }
  const exprt result = lapack_value(0.0, INFINITY);
  code_assumet within{and_exprt(
    binary_relation_exprt(result, ">=", select_constant(slot, lows)),
    binary_relation_exprt(result, "<=", select_constant(slot, highs)))};
  within.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(within);
  return result;
}

// eig of a dense matrix larger than 2x2 whose eigenvalues are real and
// distinct: each eigenvalue within its radius with its unit eigenvector of
// arbitrary sign, the pairs in any order. The residual and norm relations
// hold at every point of those boxes, so they restrict nothing; they let a
// solver relate the results to the matrix without exploring the boxes.
void numpy_call_expr::dense_eigen_pairs(
  const std::vector<std::vector<double>> &m,
  std::vector<exprt> &values,
  std::vector<std::vector<exprt>> &columns,
  eigen_bounds &bounds)
{
  if (m.size() > max_linalg_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg.eig supports only matrices up to " +
      std::to_string(max_linalg_order) + "x" +
      std::to_string(max_linalg_order));
  const dense_spectrum::eigen_system system =
    dense_spectrum::real_eigen_system("eig", m);
  const double value_radius =
    *std::max_element(system.value_radius.begin(), system.value_radius.end());
  const double vector_radius = system.vector_radius;
  bounds = {0.0, 0.0};
  for (std::size_t k = 0; k < system.values.size(); ++k)
    bounds = widest(
      bounds,
      pair_bounds(
        m,
        {system.values[k], 0.0},
        value_radius,
        as_complex(system.vectors[k]),
        vector_radius));
  for (const exprt &slot : permutation_slots(system.values.size()))
  {
    values.push_back(selected_box(slot, system.values, value_radius));
    std::vector<exprt> v;
    for (std::size_t i = 0; i < m.size(); ++i)
    {
      std::vector<double> components;
      for (const auto &vector : system.vectors)
        components.push_back(vector[i]);
      v.push_back(selected_box(slot, components, vector_radius));
    }
    columns.push_back(with_any_sign(v));
  }
}

static exprt abs_double(const exprt &value)
{
  expr2tc value2;
  migrate_expr(value, value2);
  return migrate_expr_back(abs2tc(migrate_type(double_type()), value2));
}

static exprt is_finite_double(const exprt &value)
{
  expr2tc value2;
  migrate_expr(value, value2);
  return migrate_expr_back(not2tc(or2tc(isnan2tc(value2), isinf2tc(value2))));
}

static exprt
dot_double(const std::vector<exprt> &a, const std::vector<exprt> &b);

// eig of a symmetric matrix with a cluster of eigenvalues: those as
// symmetric_eigenvalues bounds them, with their multiplicities, in any order,
// each with a vector that is not normalised. LAPACK may return any vector of a
// cluster's invariant subspace, not necessarily orthogonal to the others of the
// cluster. Its pair (w, v) is exact for A + E, ||E|| <= r, so for an
// eigenpair (lambda, u) of A, (lambda - w) u.v = -u.Ev: v is within
// r / |lambda - w| of orthogonal to u, which bounds it where w is far from
// lambda and leaves the cluster's subspace free. The residual and norm
// relations of the other routes, and even a bound keeping v from zero, are
// left out: with free vectors they keep a solver from finding
// counterexamples within minutes.
exprt numpy_call_expr::clustered_eigen_pairs(
  const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  if (n > max_linalg_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg.eig supports only matrices up to " +
      std::to_string(max_linalg_order) + "x" +
      std::to_string(max_linalg_order));
  const dense_spectrum::symmetric_system system =
    dense_spectrum::symmetric_eigen_system(m);
  const std::vector<double> &exact = system.values;
  const double r = symmetric_value_radius(m);
  std::vector<double> re_radius, im_radius;
  for (std::size_t k = 0; k < n; ++k)
  {
    const auto [first, last] = chain_of(exact, k, 2 * r);
    re_radius.push_back(r + exact[last] - exact[first]);
    im_radius.push_back(first == last ? 0.0 : r);
  }
  const std::vector<double> zeros(n, 0.0);
  std::vector<exprt> values;
  std::vector<std::vector<exprt>> columns;
  for (const exprt &slot : permutation_slots(n))
  {
    const exprt re = selected_box(slot, exact, re_radius);
    const exprt im = selected_box(slot, zeros, im_radius);
    values.push_back(make_complex(re, im));
    columns.push_back(separated_column(m, system, re, im));
  }
  return bound_eigen_tuple(
    constant_matrix_entries(m), values, columns, std::nullopt);
}

// eig of a real matrix too close to repeated for dense_eigen_pairs. The second
// column of a conjugate pair is built from the first.
exprt numpy_call_expr::squared_eigen_pairs(
  const std::vector<std::vector<double>> &m)
{
  const dense_spectrum::eigenvalue_squares squares =
    dense_spectrum::eigenvalue_squares_of("eig", m);
  const std::vector<exprt> slots = permutation_slots(m.size());
  const std::vector<exprt> values = squared_eigenvalues(squares, slots);
  std::map<std::size_t, dense_spectrum::eigenvector_space> spaces;
  for (std::size_t k = 0; k < m.size(); ++k)
    if (
      std::find(
        squares.centers.begin(), squares.centers.end(), squares.centers[k]) ==
      squares.centers.begin() + k)
      spaces[k] = dense_spectrum::eigenvector_space_of(m, squares, k);
  std::vector<std::vector<exprt>> columns;
  for (std::size_t p = 0; p < slots.size(); ++p)
    columns.push_back(squared_column(
      squares,
      spaces,
      slots[p],
      values[p],
      p == 0 ? std::vector<exprt>() : columns[p - 1]));
  return bound_eigen_tuple(
    constant_matrix_entries(m), values, columns, std::nullopt);
}

// The sum of the squares of the first `count` coefficients between low^2
// and 1, each side widened past its rounding.
static exprt coefficient_norm(
  const std::vector<exprt> &coefficients,
  std::size_t count,
  double low)
{
  exprt sum = ieee_op("ieee_mul", coefficients[0], coefficients[0]);
  for (std::size_t l = 1; l < count; ++l)
    sum = ieee_op(
      "ieee_add", sum, ieee_op("ieee_mul", coefficients[l], coefficients[l]));
  return and_exprt(
    binary_relation_exprt(
      sum, ">=", from_double(low * low * (1 - 1e-12), double_type())),
    binary_relation_exprt(sum, "<=", from_double(1 + 4e-12, double_type())));
}

// A unit vector LAPACK may return for lambda, the eigenvalue in the square
// `slot` selects: in that square's space (`spaces`, keyed by the first
// eigenvalue of each square), with any coefficients. dgeev makes a real
// eigenvalue's vector real and the second of a conjugate pair the conjugate of
// the first (`previous`).
std::vector<exprt> numpy_call_expr::squared_column(
  const dense_spectrum::eigenvalue_squares &squares,
  const std::map<std::size_t, dense_spectrum::eigenvector_space> &spaces,
  const exprt &slot,
  const exprt &lambda,
  const std::vector<exprt> &previous)
{
  const std::size_t n = squares.centers.size();
  std::size_t widest = 0;
  for (const auto &[first, space] : spaces)
    widest = std::max(widest, space.basis.size());
  std::vector<exprt> parts, coefficients;
  for (std::size_t i = 0; i < 2 * n; ++i)
    parts.push_back(lapack_value(0.0, INFINITY));
  for (std::size_t l = 0; l < widest; ++l)
    coefficients.push_back(lapack_value(0.0, 1 + 1e-12));
  exprt::operandst relations;
  for (const auto &[first, space] : spaces)
  {
    exprt::operandst selected;
    for (std::size_t k = first; k < n; ++k)
      if (squares.centers[k] == squares.centers[first])
        selected.push_back(equality_exprt(slot, from_integer(k, size_type())));
    const exprt radius = from_double(space.radius, double_type());
    exprt::operandst within;
    for (std::size_t i = 0; i < 2 * n; ++i)
    {
      exprt offset = parts[i];
      for (std::size_t l = 0; l < space.basis.size(); ++l)
        if (space.basis[l][i] != 0.0)
          offset = ieee_op(
            "ieee_sub",
            offset,
            ieee_op(
              "ieee_mul",
              from_double(space.basis[l][i], double_type()),
              coefficients[l]));
      within.push_back(binary_relation_exprt(abs_double(offset), "<=", radius));
    }
    if (!space.basis.empty())
      within.push_back(coefficient_norm(
        coefficients, space.basis.size(), space.coefficient_norm));
    relations.push_back(
      or_exprt(not_exprt(or_exprt(selected)), and_exprt(within)));
  }
  const exprt zero = from_double(0.0, double_type());
  const exprt imag = complex_part(lambda, "imag");
  std::vector<exprt> column;
  for (std::size_t i = 0; i < n; ++i)
  {
    const exprt &re = parts[i], &im = parts[n + i];
    relations.push_back(or_exprt(
      not_exprt(equality_exprt(imag, zero)), equality_exprt(im, zero)));
    if (!previous.empty())
      relations.push_back(or_exprt(
        not_exprt(binary_relation_exprt(imag, "<", zero)),
        and_exprt(
          equality_exprt(re, complex_part(previous[i], "real")),
          equality_exprt(
            im, negate_double(complex_part(previous[i], "imag"))))));
    column.push_back(make_complex(re, im));
  }
  code_assumet assumption{and_exprt(relations)};
  assumption.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(assumption);
  return column;
}

// A vector for the eigenvalue re + i im, as clustered_eigen_pairs bounds it,
// not normalised and possibly zero: real for a real eigenvalue, each part of
// a component within 1,
// and orthogonal to within r / (close_width / 2) to the eigenvectors of the
// eigenvalues of m at least close_width / 2 from re.
std::vector<exprt> numpy_call_expr::separated_column(
  const std::vector<std::vector<double>> &m,
  const dense_spectrum::symmetric_system &system,
  const exprt &re,
  const exprt &im)
{
  const std::size_t n = m.size();
  const double far = close_width(m) / 2;
  // The computed eigenvectors and the rounding of u.v err by far less.
  const exprt reach =
    from_double(symmetric_value_radius(m) / far + 1e-14, double_type());
  const exprt zero = from_double(0.0, double_type());
  std::vector<exprt> x, y;
  exprt::operandst real_vector;
  for (std::size_t i = 0; i < n; ++i)
  {
    x.push_back(lapack_value(0.0, 1.0 + 1e-12));
    y.push_back(lapack_value(0.0, 1.0 + 1e-12));
    real_vector.push_back(equality_exprt(y.back(), zero));
  }
  exprt::operandst relations{
    or_exprt(not_exprt(equality_exprt(im, zero)), and_exprt(real_vector))};
  for (std::size_t k = 0; k < n; ++k)
  {
    const exprt near_value = binary_relation_exprt(
      abs_double(
        ieee_op("ieee_sub", re, from_double(system.values[k], double_type()))),
      "<=",
      from_double(far, double_type()));
    const std::vector<exprt> u = constant_row(system.vectors[k]);
    relations.push_back(or_exprt(
      near_value,
      and_exprt(
        binary_relation_exprt(abs_double(dot_double(u, x)), "<=", reach),
        binary_relation_exprt(abs_double(dot_double(u, y)), "<=", reach))));
  }
  code_assumet within{and_exprt(relations)};
  within.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(within);
  std::vector<exprt> column;
  for (std::size_t i = 0; i < n; ++i)
    column.push_back(make_complex(x[i], y[i]));
  return column;
}

// The residual and norm relations of a complex eigenvector as a program
// over the complex128 results spells them: the real and imaginary parts of
// A v - lambda v within `relation.residual` (each is at most its
// magnitude), the sum of |v_i|^2 within `relation.norm` of 1 and, for a real
// eigenvalue's real vector, the real part of the sum of v_i * v_i minus 1.
// Bounding the parts rather than abs() keeps the relations free of square
// roots, which makes counterexamples slow to find.
void numpy_call_expr::bind_complex_eigenvector(
  const std::vector<std::vector<exprt>> &m,
  const exprt &lambda,
  const std::vector<exprt> &v,
  const eigen_relation &relation)
{
  complex_handler &complex = converter_.get_complex_handler();
  const nlohmann::json none = nlohmann::json::object();
  const auto op = [&](const char *name, const exprt &x, const exprt &y) {
    return complex.handle_binary_op(name, x, y, none);
  };
  const auto near =
    [&](
      const exprt &z, const char *part, const exprt &bound, const exprt &when) {
      code_assumet within{or_exprt(
        or_exprt(not_exprt(when), relation.excused),
        binary_relation_exprt(abs_double(complex_part(z, part)), "<=", bound))};
      within.location() = converter_.get_location_from_decl(call_);
      converter_.add_instruction(within);
    };
  const exprt one = from_double(1.0, double_type());
  for (std::size_t i = 0; i < m.size(); ++i)
  {
    exprt sum = op("Mult", m[i][0], v[0]);
    for (std::size_t j = 1; j < m.size(); ++j)
      sum = op("Add", sum, op("Mult", m[i][j], v[j]));
    const exprt residual = op("Sub", sum, op("Mult", lambda, v[i]));
    for (const char *part : {"real", "imag"})
      near(residual, part, relation.residual, true_exprt());
  }
  exprt squares = nil_exprt(), products = nil_exprt();
  for (const exprt &x : v)
  {
    const exprt re = complex_part(x, "real"), im = complex_part(x, "imag");
    for (const exprt &term :
         {ieee_op("ieee_mul", re, re), ieee_op("ieee_mul", im, im)})
      squares = squares.is_nil() ? term : ieee_op("ieee_add", squares, term);
    const exprt product = op("Mult", x, x);
    products = products.is_nil() ? product : op("Add", products, product);
  }
  code_assumet unit{binary_relation_exprt(
    abs_double(ieee_op("ieee_sub", squares, one)), "<=", relation.norm)};
  unit.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(unit);
  // A real matrix's real eigenvalue has a real vector, whose v.v has no
  // imaginary part to bound.
  if (relation.real_vectors)
    near(
      op("Sub", products, one),
      "real",
      relation.norm,
      equality_exprt(
        complex_part(lambda, "imag"), from_double(0.0, double_type())));
}

static exprt conjugate(const exprt &z)
{
  return make_complex(
    complex_part(z, "real"), negate_double(complex_part(z, "imag")));
}

static exprt negated_complex(const exprt &z)
{
  return make_complex(
    negate_double(complex_part(z, "real")),
    negate_double(complex_part(z, "imag")));
}

// The orders LAPACK may return a spectrum in: its blocks (a real
// eigenvalue, or, with `pairs`, a conjugate pair with the positive
// imaginary part first; any eigenvalue of a complex matrix) in any order,
// as the indices of the eigenvalues at each position.
static std::vector<std::vector<std::size_t>>
block_orders(const std::vector<std::complex<double>> &values, bool pairs)
{
  std::vector<std::vector<std::size_t>> blocks;
  for (std::size_t k = 0; k < values.size(); ++k)
  {
    blocks.push_back({k});
    if (pairs && values[k].imag() > 0)
      blocks.back().push_back(++k);
  }
  std::vector<std::size_t> permutation(blocks.size());
  std::iota(permutation.begin(), permutation.end(), 0);
  std::vector<std::vector<std::size_t>> orders;
  do
  {
    orders.emplace_back();
    for (std::size_t block : permutation)
      orders.back().insert(
        orders.back().end(), blocks[block].begin(), blocks[block].end());
  } while (std::next_permutation(permutation.begin(), permutation.end()));
  return orders;
}

static exprt
select_index(const exprt &choice, const std::vector<std::size_t> &values)
{
  exprt chosen = from_integer(values.back(), size_type());
  for (std::size_t i = values.size() - 1; i-- > 0;)
    chosen = if_exprt(
      equality_exprt(choice, from_integer(i, size_type())),
      from_integer(values[i], size_type()),
      chosen);
  return chosen;
}

// The index of the eigenvalue at each position under one of `orders`,
// chosen nondeterministically; second[p] holds when position p has the
// conjugate of the eigenvalue before it.
std::vector<exprt> numpy_call_expr::spectrum_order(
  const std::vector<std::vector<std::size_t>> &orders,
  const std::vector<bool> &is_second,
  std::vector<exprt> &second)
{
  exprt choice = from_integer(0, size_type());
  if (orders.size() > 1)
  {
    choice = nondet_value(size_type(), "$order$");
    code_assumet bounded{binary_relation_exprt(
      choice, "<", from_integer(orders.size(), size_type()))};
    bounded.location() = converter_.get_location_from_decl(call_);
    converter_.add_instruction(bounded);
  }
  std::vector<exprt> slots;
  for (std::size_t p = 0; p < orders.front().size(); ++p)
  {
    std::vector<std::size_t> at, flags;
    for (const auto &order : orders)
    {
      at.push_back(order[p]);
      flags.push_back(is_second[order[p]] ? 1 : 0);
    }
    slots.push_back(select_index(choice, at));
    second.push_back(equality_exprt(
      select_index(choice, flags), from_integer(1, size_type())));
  }
  return slots;
}

// eig and eigvals of a real matrix with a complex conjugate pair, which
// NumPy returns as complex128.
exprt numpy_call_expr::complex_spectrum(
  const std::vector<std::vector<double>> &m,
  bool with_vectors)
{
  const std::string function = with_vectors ? "eig" : "eigvals";
  if (m.size() > max_linalg_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function + " supports only matrices up to " +
      std::to_string(max_linalg_order) + "x" +
      std::to_string(max_linalg_order));
  return spectrum_result(
    as_complex_matrix(m),
    dense_spectrum::complex_eigen_system_of(function, m),
    with_vectors,
    true);
}

// eig and eigvals of a complex matrix up to 3x3: its eigenvalues come in any
// order (each a block of its own) and none is the conjugate of another.
exprt numpy_call_expr::complex_input_spectrum(
  const dense_spectrum::complex_matrix &m,
  bool with_vectors)
{
  const std::string function = with_vectors ? "eig" : "eigvals";
  if (m.size() > 3)
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function +
      " of a complex matrix larger than 3x3 is not supported");
  return spectrum_result(
    m,
    dense_spectrum::complex_input_eigen_system(function, m),
    with_vectors,
    false);
}

// The entries of a constant matrix as a program reads them: doubles for a
// real one, complex128 for a complex one.
static std::vector<std::vector<exprt>>
matrix_entries(const dense_spectrum::complex_matrix &m, bool real_input)
{
  std::vector<std::vector<exprt>> entries;
  for (const auto &row : m)
  {
    entries.emplace_back();
    for (const std::complex<double> &x : row)
    {
      const exprt re = from_double(x.real(), double_type());
      entries.back().push_back(
        real_input ? re
                   : make_complex(re, from_double(x.imag(), double_type())));
    }
  }
  return entries;
}

// eig's or eigvals' complex128 results: each eigenvalue within its radius;
// for a real matrix each pair exactly conjugate with the positive
// imaginary part first, the blocks in any order. An eigenvector is within
// the radius of one of its candidates (LAPACK makes its largest component
// real), with either sign, and the second of a pair is the conjugate of the
// first.
exprt numpy_call_expr::spectrum_result(
  const dense_spectrum::complex_matrix &m,
  const dense_spectrum::complex_eigen_system &system,
  bool with_vectors,
  bool real_input)
{
  std::vector<double> re, im, re_radius, im_radius;
  std::vector<bool> is_second;
  for (std::size_t k = 0; k < system.values.size(); ++k)
  {
    re.push_back(system.values[k].real());
    im.push_back(system.values[k].imag());
    re_radius.push_back(system.value_radius[k]);
    im_radius.push_back(
      real_input && im.back() == 0.0 ? 0.0 : system.value_radius[k]);
    is_second.push_back(real_input && im.back() < 0);
  }
  std::vector<exprt> second;
  const std::vector<exprt> slots =
    spectrum_order(block_orders(system.values, real_input), is_second, second);
  std::vector<exprt> values;
  for (std::size_t p = 0; p < slots.size(); ++p)
  {
    const exprt own = make_complex(
      selected_box(slots[p], re, re_radius),
      selected_box(slots[p], im, im_radius));
    values.push_back(
      p == 0 ? own : if_exprt(second[p], conjugate(values[p - 1]), own));
  }
  if (!with_vectors)
    return complex_array(values);
  eigen_bounds bounds{0.0, 0.0};
  const std::vector<std::vector<exprt>> columns =
    eigenvector_columns(m, system, slots, second, bounds);
  std::optional<eigen_relation> relation = literal_relation(bounds);
  if (relation)
    relation->real_vectors = real_input;
  return bound_eigen_tuple(
    matrix_entries(m, real_input), values, columns, relation);
}

// eig's (w, v), its eigenvector relations read from the stored results.
exprt numpy_call_expr::bound_eigen_tuple(
  const std::vector<std::vector<exprt>> &m,
  const std::vector<exprt> &values,
  const std::vector<std::vector<exprt>> &columns,
  const std::optional<eigen_relation> &relation)
{
  const exprt w = stored(complex_array(values));
  const exprt v = stored(complex_columns(columns));
  if (relation)
    for (std::size_t p = 0; p < values.size(); ++p)
    {
      std::vector<exprt> column;
      for (std::size_t i = 0; i < values.size(); ++i)
        column.push_back(index_exprt(
          index_exprt(v, from_integer(i, size_type()), v.type().subtype()),
          from_integer(p, size_type()),
          get_complex_struct_type()));
      bind_complex_eigenvector(
        m,
        index_exprt(w, from_integer(p, size_type()), get_complex_struct_type()),
        column,
        *relation);
    }
  return linalg_tuple({w, v});
}

// The eigenvector at each position of complex_spectrum's eigenvalues.
std::vector<std::vector<exprt>> numpy_call_expr::eigenvector_columns(
  const dense_spectrum::complex_matrix &m,
  const dense_spectrum::complex_eigen_system &system,
  const std::vector<exprt> &slots,
  const std::vector<exprt> &second,
  eigen_bounds &bounds)
{
  const std::size_t n = m.size();
  const double r = system.vector_radius;
  std::vector<std::size_t> first, last;
  std::vector<std::vector<double>> re(n), im(n), im_radius(n);
  for (std::size_t k = 0; k < system.candidates.size(); ++k)
  {
    first.push_back(re[0].size());
    for (const auto &candidate : system.candidates[k])
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        re[i].push_back(candidate.vector[i].real());
        im[i].push_back(candidate.vector[i].imag());
        const bool exact =
          candidate.real_component == n || candidate.real_component == i;
        im_radius[i].push_back(exact ? 0.0 : r);
      }
      bounds = widest(
        bounds,
        pair_bounds(
          m, system.values[k], system.value_radius[k], candidate.vector, r));
    }
    last.push_back(re[0].size());
  }
  std::vector<std::vector<exprt>> columns;
  for (std::size_t p = 0; p < slots.size(); ++p)
  {
    const exprt pick = nondet_value(size_type(), "$phase$");
    code_assumet among{and_exprt(
      binary_relation_exprt(pick, ">=", select_index(slots[p], first)),
      binary_relation_exprt(pick, "<", select_index(slots[p], last)))};
    among.location() = converter_.get_location_from_decl(call_);
    converter_.add_instruction(among);
    const exprt flip = nondet_bool();
    std::vector<exprt> column;
    for (std::size_t i = 0; i < n; ++i)
    {
      const exprt own = make_complex(
        selected_box(pick, re[i], r), selected_box(pick, im[i], im_radius[i]));
      const exprt signed_own = if_exprt(flip, negated_complex(own), own);
      column.push_back(
        p == 0 ? signed_own
               : if_exprt(second[p], conjugate(columns[p - 1][i]), signed_own));
    }
    columns.push_back(column);
  }
  return columns;
}

// The value of a cofactor expansion and the sum of its terms' magnitudes.
static std::pair<exprt, exprt>
cofactor_terms(const std::vector<std::vector<exprt>> &m)
{
  if (m.size() == 1)
    return {m[0][0], abs_double(m[0][0])};
  exprt value, magnitude;
  for (std::size_t j = 0; j < m.size(); ++j)
  {
    std::vector<std::vector<exprt>> minor;
    for (std::size_t i = 1; i < m.size(); ++i)
    {
      minor.push_back(m[i]);
      minor.back().erase(minor.back().begin() + j);
    }
    const auto [minor_value, minor_magnitude] = cofactor_terms(minor);
    const exprt term = ieee_op("ieee_mul", m[0][j], minor_value);
    const exprt size =
      ieee_op("ieee_mul", abs_double(m[0][j]), minor_magnitude);
    if (j == 0)
    {
      value = term;
      magnitude = size;
      continue;
    }
    value = ieee_op(j % 2 ? "ieee_sub" : "ieee_add", value, term);
    magnitude = ieee_op("ieee_add", magnitude, size);
  }
  return {value, magnitude};
}

// The entries of a rank 1 or 2 `array` as doubles: the rows of a matrix, or
// one row for a vector.
static std::vector<std::vector<exprt>>
array_entries(const exprt &array, const std::vector<int> &shape)
{
  std::vector<exprt> rows = {array};
  if (shape.size() == 2)
  {
    rows.clear();
    for (int i = 0; i < shape[0]; ++i)
      rows.push_back(
        np_index(array, from_integer(i, size_type()), array.type().subtype()));
  }
  std::vector<std::vector<exprt>> entries;
  for (const exprt &row : rows)
  {
    entries.emplace_back();
    for (int j = 0; j < shape.back(); ++j)
    {
      const exprt entry =
        np_index(row, from_integer(j, size_type()), row.type().subtype());
      entries.back().push_back(
        entry.type() == double_type() ? entry
                                      : typecast_exprt(entry, double_type()));
    }
  }
  return entries;
}

// The entries of a numeric operand known only at run time, read from it
// once. `shape` is set for any numeric operand, empty for a scalar; there
// are no entries beyond rank 2.
std::vector<std::vector<exprt>> numpy_call_expr::runtime_entries(
  const nlohmann::json &arg,
  std::optional<std::vector<int>> &shape)
{
  exprt *lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  const exprt value = converter_.get_expr(arg);
  converter_.current_lhs = lhs;
  const typet &leaf = array_leaf_type(value.type());
  if (!type_utils::is_number_type(leaf) || leaf == char_type())
    return {};
  shape = type_handler_.get_array_type_shape(value.type());
  if (shape->empty())
    bind_once(value);
  if (shape->empty() || shape->size() > 2)
    return {};
  return array_entries(bind_array_once(value), *shape);
}

// Any double within `radius` of `value`, or any double at all when the
// radius or the value is not finite.
exprt numpy_call_expr::within_radius(const exprt &value, const exprt &radius)
{
  const exprt result = lapack_value(0.0, INFINITY);
  code_assumet within{or_exprt(
    not_exprt(and_exprt(is_finite_double(radius), is_finite_double(value))),
    and_exprt(
      binary_relation_exprt(result, ">=", ieee_op("ieee_sub", value, radius)),
      binary_relation_exprt(
        result, "<=", ieee_op("ieee_add", value, radius))))};
  within.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(within);
  return result;
}

// The largest (`better` ">") or smallest magnitude, NaN when one is NaN.
static exprt
extreme_magnitude(const std::vector<exprt> &magnitudes, const char *better)
{
  exprt extreme = magnitudes.front();
  exprt::operandst nans;
  for (const exprt &magnitude : magnitudes)
  {
    extreme = if_exprt(
      binary_relation_exprt(magnitude, better, extreme), magnitude, extreme);
    expr2tc magnitude2;
    migrate_expr(magnitude, magnitude2);
    nans.push_back(migrate_expr_back(isnan2tc(magnitude2)));
  }
  return if_exprt(or_exprt(nans), from_double(NAN, double_type()), extreme);
}

// The sum of the magnitudes, or the square root of the sum of their squares.
static exprt
sum_of_magnitudes(const std::vector<exprt> &magnitudes, bool squares)
{
  exprt sum = nil_exprt();
  for (const exprt &magnitude : magnitudes)
  {
    const exprt term =
      squares ? ieee_op("ieee_mul", magnitude, magnitude) : magnitude;
    sum = sum.is_nil() ? term : ieee_op("ieee_add", sum, term);
  }
  if (!squares)
    return sum;
  exprt root("ieee_sqrt", double_type());
  root.copy_to_operands(sum);
  root.add("rounding_mode") =
    symbol_exprt("c:@__ESBMC_rounding_mode", int_type());
  return root;
}

// det of a matrix of order at most 3 with entries known only at run time:
// the cofactor expansion, within lapack_tolerance of the sum of its terms'
// magnitudes, which covers LU's rounding and NumPy's sum of logarithms.
exprt numpy_call_expr::symbolic_det(const std::vector<std::vector<exprt>> &m)
{
  const auto [value, magnitude] = cofactor_terms(m);
  return within_radius(
    value,
    ieee_op(
      "ieee_mul", from_double(lapack_tolerance, double_type()), magnitude));
}

// The largest magnitude among `values`, NaN when one is NaN.
static exprt largest_magnitude(const std::vector<exprt> &values)
{
  std::vector<exprt> magnitudes;
  for (const exprt &value : values)
    magnitudes.push_back(abs_double(value));
  return extreme_magnitude(magnitudes, ">");
}

// The largest row sum of magnitudes, NaN when one is NaN.
static exprt infinity_norm(const std::vector<std::vector<exprt>> &m)
{
  std::vector<exprt> sums;
  for (const auto &row : m)
  {
    std::vector<exprt> magnitudes;
    for (const exprt &entry : row)
      magnitudes.push_back(abs_double(entry));
    sums.push_back(sum_of_magnitudes(magnitudes, false));
  }
  return extreme_magnitude(sums, ">");
}

static exprt
dot_double(const std::vector<exprt> &a, const std::vector<exprt> &b)
{
  std::vector<exprt> terms;
  for (std::size_t k = 0; k < a.size(); ++k)
    terms.push_back(ieee_op("ieee_mul", a[k], b[k]));
  return sum_of_magnitudes(terms, false);
}

// Assumes |residual| <= bound, a relation LAPACK's result satisfies, unless
// `excused`; a bound that is not finite does not satisfy it.
void numpy_call_expr::assume_near(
  const exprt &residual,
  const exprt &bound,
  const exprt &excused)
{
  code_assumet near{or_exprt(
    excused,
    and_exprt(
      is_finite_double(bound),
      binary_relation_exprt(abs_double(residual), "<=", bound)))};
  near.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(near);
}

// Whether any of `values` overflows: a relation over it would hold for no
// result, so it must constrain nothing.
static exprt any_not_finite(const std::vector<exprt> &values)
{
  exprt::operandst finite;
  for (const exprt &value : values)
    finite.push_back(is_finite_double(value));
  return not_exprt(and_exprt(finite));
}

// The cofactor (-1)^(i+j) det(m without row i and column j).
static exprt
cofactor(const std::vector<std::vector<exprt>> &m, std::size_t i, std::size_t j)
{
  if (m.size() == 1)
    return from_double(1.0, double_type());
  std::vector<std::vector<exprt>> minor;
  for (std::size_t r = 0; r < m.size(); ++r)
  {
    if (r == i)
      continue;
    minor.push_back(m[r]);
    minor.back().erase(minor.back().begin() + j);
  }
  const exprt value = cofactor_terms(minor).first;
  return (i + j) % 2 ? negate_double(value) : value;
}

static exprt product(const std::vector<exprt> &factors)
{
  exprt result = factors.front();
  for (std::size_t k = 1; k < factors.size(); ++k)
    result = ieee_op("ieee_mul", result, factors[k]);
  return result;
}

static std::vector<exprt>
adjugate_entries(const std::vector<std::vector<exprt>> &m)
{
  std::vector<exprt> entries;
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = 0; j < m.size(); ++j)
      entries.push_back(cofactor(m, j, i));
  return entries;
}

// Whether neither X nor its residual can overflow: |X| <= (n-1)!
// max(||m||, 1)^(n-1) |B| / |det|, and |m||X| one factor more.
static exprt representable_solution(
  const exprt &det,
  const exprt &norm,
  const exprt &rhs_norm,
  std::size_t n)
{
  const exprt one = from_double(1.0, double_type());
  exprt power = ieee_op("ieee_add", one, rhs_norm);
  for (std::size_t k = 0; k < n; ++k)
    power = ieee_op(
      "ieee_mul",
      power,
      if_exprt(binary_relation_exprt(norm, ">", one), norm, one));
  return binary_relation_exprt(
    ieee_op("ieee_mul", abs_double(det), from_double(1e300, double_type())),
    ">",
    power);
}

static std::vector<std::vector<exprt>> identity_columns(std::size_t n)
{
  std::vector<std::vector<exprt>> columns;
  for (std::size_t j = 0; j < n; ++j)
  {
    columns.emplace_back();
    for (std::size_t i = 0; i < n; ++i)
      columns.back().push_back(from_double(i == j ? 1.0 : 0.0, double_type()));
  }
  return columns;
}

static exprt columns_as_matrix(const std::vector<std::vector<exprt>> &columns)
{
  std::vector<exprt> rows;
  for (std::size_t i = 0; i < columns.size(); ++i)
  {
    std::vector<exprt> row;
    for (const auto &column : columns)
      row.push_back(column[i]);
    rows.push_back(double_array(row));
  }
  return double_array(rows);
}

// |m x - b| within lapack_tolerance (2n ||m|| max|x| + |b|), the backward
// error of the solution x of m x = b, unless that bound or x is not finite.
// `norms` holds ||m|| (infinity norm) and max|b|.
void numpy_call_expr::bind_backward_residual(
  const std::vector<std::vector<exprt>> &m,
  const std::vector<exprt> &x,
  const std::vector<exprt> &b,
  const std::pair<exprt, exprt> &norms)
{
  const exprt order = from_double(2.0 * m.size(), double_type());
  const exprt reach = ieee_op(
    "ieee_add",
    product({order, norms.first, largest_magnitude(x)}),
    norms.second);
  const exprt bound = ieee_op(
    "ieee_add",
    product({from_double(lapack_tolerance, double_type()), reach}),
    from_double(1e-300, double_type()));
  std::vector<exprt> finite = x;
  finite.push_back(reach);
  const exprt excused = any_not_finite(finite);
  for (std::size_t i = 0; i < m.size(); ++i)
    assume_near(ieee_op("ieee_sub", dot_double(m[i], x), b[i]), bound, excused);
}

// inv(m), or solve(m, b) when `b` has entries, for a matrix of order at most
// 3 known only at run time. LU with partial pivoting is backward stable:
// LAPACK's X satisfies |m X - B| <= c u |L||U||X|. While
// |det| > lapack_tolerance n ||m|| max|adj m|, m is far enough from singular
// that |X| <= 2n max|adj m| |B| / |det|, so |m X - B| |det| is within
// lapack_tolerance (2n ||m|| max|adj m| + |det|) |B|, a relation linear in X
// that also covers evaluating the residual in doubles. Below that LAPACK may
// meet a zero pivot: the call may raise LinAlgError. However conditioned m
// is, a result X solves m + E for |E| within lapack_tolerance ||m||, so
// |m X - B| is within lapack_tolerance (2n ||m|| max|X| + |B|): a relation
// that bounds X nowhere, but its residual everywhere, unless X or that
// bound may overflow.
exprt numpy_call_expr::runtime_inverse(
  const std::vector<std::vector<exprt>> &m,
  const std::vector<exprt> &b)
{
  const std::size_t n = m.size();
  const exprt det = cofactor_terms(m).first;
  const exprt tolerance = from_double(lapack_tolerance, double_type());
  const exprt order = from_double(static_cast<double>(n), double_type());
  const exprt norm = infinity_norm(m);
  const exprt largest_cofactor = largest_magnitude(adjugate_entries(m));
  const exprt rhs_norm =
    b.empty() ? from_double(1.0, double_type()) : largest_magnitude(b);
  const exprt ill_conditioned = not_exprt(binary_relation_exprt(
    abs_double(det), ">", product({tolerance, order, norm, largest_cofactor})));
  raise_linalg(
    "LinAlgError",
    "Singular matrix",
    and_exprt(ill_conditioned, nondet_bool()));
  const exprt excused = or_exprt(
    ill_conditioned, not_exprt(representable_solution(det, norm, rhs_norm, n)));
  const exprt bound = ieee_op(
    "ieee_add",
    product(
      {tolerance,
       rhs_norm,
       ieee_op(
         "ieee_add",
         product({ieee_op("ieee_add", order, order), norm, largest_cofactor}),
         abs_double(det))}),
    from_double(1e-300, double_type()));
  const exprt unbounded = or_exprt(excused, any_not_finite({bound}));
  std::vector<std::vector<exprt>> columns;
  for (const std::vector<exprt> &target :
       b.empty() ? identity_columns(n) : std::vector<std::vector<exprt>>{b})
  {
    std::vector<exprt> column;
    for (std::size_t i = 0; i < n; ++i)
      column.push_back(lapack_value(0.0, INFINITY));
    for (std::size_t i = 0; i < n; ++i)
      assume_near(
        ieee_op(
          "ieee_mul",
          ieee_op("ieee_sub", dot_double(m[i], column), target[i]),
          det),
        bound,
        unbounded);
    bind_backward_residual(m, column, target, {norm, rhs_norm});
    columns.push_back(column);
  }
  return b.empty() ? columns_as_matrix(columns) : double_array(columns.front());
}

static exprt entries_finite(const std::vector<std::vector<exprt>> &m)
{
  exprt::operandst finite;
  for (const auto &row : m)
    for (const exprt &entry : row)
      finite.push_back(is_finite_double(entry));
  return and_exprt(finite);
}

// The sum of the entries' magnitudes, at least the matrix's 2-norm.
static exprt entry_scale(const std::vector<std::vector<exprt>> &m)
{
  std::vector<exprt> magnitudes;
  for (const auto &row : m)
    for (const exprt &entry : row)
      magnitudes.push_back(abs_double(entry));
  return sum_of_magnitudes(magnitudes, false);
}

static exprt within_floor(const exprt &bound)
{
  return ieee_op("ieee_add", bound, from_double(1e-300, double_type()));
}

// The eigenvalues of a 2x2 matrix known only at run time, as (real, imag)
// pairs. LAPACK's are the eigenvalues of a matrix within rounding of m, so
// their sum and product are within lapack_tolerance S and S^2 (S the sum of
// the entries' magnitudes) of the trace and the determinant: relations
// without square roots that hold however ill-conditioned the eigenvalues
// are. They are a real pair or, with the positive imaginary part first, a
// conjugate pair, as the discriminant decides up to rounding.
std::vector<std::pair<exprt, exprt>>
numpy_call_expr::runtime_eigenvalues(const std::vector<std::vector<exprt>> &m)
{
  raise_linalg(
    "LinAlgError",
    "Array must not contain infs or NaNs",
    not_exprt(entries_finite(m)));
  const exprt &a = m[0][0], &b = m[0][1], &c = m[1][0], &d = m[1][1];
  const exprt tolerance = from_double(lapack_tolerance, double_type());
  const exprt scale = entry_scale(m);
  const exprt sum_bound = within_floor(ieee_op("ieee_mul", tolerance, scale));
  const exprt product_bound = within_floor(product({tolerance, scale, scale}));
  const exprt difference = ieee_op("ieee_sub", a, d);
  const exprt discriminant = ieee_op(
    "ieee_add",
    ieee_op("ieee_mul", difference, difference),
    product({from_double(4.0, double_type()), b, c}));
  const exprt trace = ieee_op("ieee_add", a, d);
  const exprt det =
    ieee_op("ieee_sub", ieee_op("ieee_mul", a, d), ieee_op("ieee_mul", b, c));
  const exprt excused =
    any_not_finite({product_bound, discriminant, trace, det});
  const exprt slack =
    ieee_op("ieee_mul", from_double(16.0, double_type()), product_bound);
  const exprt real = nondet_bool();
  const exprt re1 = lapack_value(0.0, INFINITY),
              re2 = lapack_value(0.0, INFINITY);
  const exprt im1 = lapack_value(0.0, INFINITY),
              im2 = lapack_value(0.0, INFINITY);
  const exprt zero = from_double(0.0, double_type());
  code_assumet shape{if_exprt(
    real,
    and_exprt(
      or_exprt(
        excused,
        binary_relation_exprt(discriminant, ">=", negate_double(slack))),
      and_exprt(equality_exprt(im1, zero), equality_exprt(im2, zero))),
    and_exprt(
      or_exprt(excused, binary_relation_exprt(discriminant, "<=", slack)),
      and_exprt(
        and_exprt(
          equality_exprt(re1, re2), equality_exprt(im2, negate_double(im1))),
        binary_relation_exprt(im1, ">=", zero))))};
  shape.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(shape);
  assume_near(
    ieee_op("ieee_sub", ieee_op("ieee_add", re1, re2), trace),
    sum_bound,
    excused);
  assume_near(
    ieee_op(
      "ieee_sub",
      ieee_op(
        "ieee_sub",
        ieee_op("ieee_mul", re1, re2),
        ieee_op("ieee_mul", im1, im2)),
      det),
    product_bound,
    excused);
  return {{re1, im1}, {re2, im2}};
}

// The eigenvalues of a 3x3 matrix known only at run time, as (real, imag)
// pairs: a real eigenvalue t (a real 3x3 matrix always has one) and the two
// roots of the quadratic that deflating it leaves, a real pair or a
// conjugate pair with the positive imaginary part first, before or after t.
// LAPACK's are those of a matrix within lapack_tolerance S of m (S the sum
// of the entries' magnitudes, at least its 2-norm and every eigenvalue's
// magnitude), so det(m - t I), the sum of all three and the sum of their
// pairwise products are within 144, 6 and 24 times lapack_tolerance S^3, S
// and S^2 of zero, the trace and the sum of the principal 2x2 minors (the
// first-order perturbation, doubled for the rest and for rounding). These
// fix the spectrum, and leave the solver one root to find at a time.
std::vector<std::pair<exprt, exprt>> numpy_call_expr::runtime_eigenvalues_3x3(
  const std::vector<std::vector<exprt>> &m)
{
  raise_linalg(
    "LinAlgError",
    "Array must not contain infs or NaNs",
    not_exprt(entries_finite(m)));
  const auto mul = [](const exprt &x, const exprt &y) {
    return ieee_op("ieee_mul", x, y);
  };
  const auto add = [](const exprt &x, const exprt &y) {
    return ieee_op("ieee_add", x, y);
  };
  const auto sub = [](const exprt &x, const exprt &y) {
    return ieee_op("ieee_sub", x, y);
  };
  const exprt tolerance = from_double(lapack_tolerance, double_type());
  const exprt scale = entry_scale(m);
  const exprt trace = add(add(m[0][0], m[1][1]), m[2][2]);
  exprt minors = nil_exprt();
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = i + 1; j < 3; ++j)
    {
      const exprt minor = sub(mul(m[i][i], m[j][j]), mul(m[i][j], m[j][i]));
      minors = minors.is_nil() ? minor : add(minors, minor);
    }
  const exprt t = lapack_value(0.0, INFINITY);
  std::vector<std::vector<exprt>> shifted = m;
  for (std::size_t i = 0; i < 3; ++i)
    shifted[i][i] = sub(m[i][i], t);
  const exprt characteristic = cofactor_terms(shifted).first;
  const exprt sum_bound =
    within_floor(product({from_double(6.0, double_type()), tolerance, scale}));
  const exprt pair_bound = within_floor(
    product({from_double(24.0, double_type()), tolerance, scale, scale}));
  const exprt root_bound = within_floor(product(
    {from_double(144.0, double_type()), tolerance, scale, scale, scale}));
  // While 1000 S^3 is finite, so is every term below.
  const exprt excused = any_not_finite(
    {root_bound,
     trace,
     minors,
     product({from_double(1e3, double_type()), scale, scale, scale})});
  const exprt re1 = lapack_value(0.0, INFINITY),
              re2 = lapack_value(0.0, INFINITY);
  const exprt im1 = lapack_value(0.0, INFINITY),
              im2 = lapack_value(0.0, INFINITY);
  const exprt zero = from_double(0.0, double_type());
  const exprt reach = ieee_op("ieee_add", scale, scale);
  exprt::operandst within;
  for (const exprt &part : {t, re1, re2, im1, im2})
    within.push_back(binary_relation_exprt(abs_double(part), "<=", reach));
  code_assumet bounded{or_exprt(excused, and_exprt(within))};
  bounded.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(bounded);
  code_assumet shape{or_exprt(
    and_exprt(equality_exprt(im1, zero), equality_exprt(im2, zero)),
    and_exprt(
      and_exprt(
        equality_exprt(re1, re2), equality_exprt(im2, negate_double(im1))),
      binary_relation_exprt(im1, ">", zero)))};
  shape.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(shape);
  const exprt rest = add(re1, re2);
  assume_near(characteristic, root_bound, excused);
  assume_near(sub(add(rest, t), trace), sum_bound, excused);
  assume_near(
    sub(add(sub(mul(re1, re2), mul(im1, im2)), mul(t, rest)), minors),
    pair_bound,
    excused);
  const exprt first = nondet_bool();
  const auto at = [&](const exprt &when_first, const exprt &otherwise) {
    return if_exprt(first, when_first, otherwise);
  };
  const exprt w = stored(complex_array(
    {make_complex(at(t, re1), at(zero, im1)),
     make_complex(at(re1, re2), at(im1, im2)),
     make_complex(at(re2, t), at(im2, zero))}));
  // The trace relation again over the eigenvalues in the order the program
  // reads them, which a sum over the results then matches.
  std::vector<std::pair<exprt, exprt>> positions;
  exprt total = nil_exprt();
  for (std::size_t k = 0; k < 3; ++k)
  {
    const exprt value =
      index_exprt(w, from_integer(k, size_type()), get_complex_struct_type());
    positions.emplace_back(
      complex_part(value, "real"), complex_part(value, "imag"));
    total = total.is_nil() ? value
                           : converter_.get_complex_handler().handle_binary_op(
                               "Add", total, value, nlohmann::json::object());
  }
  assume_near(sub(complex_part(total, "real"), trace), sum_bound, excused);
  return positions;
}

// eig of a 2x2 or 3x3 matrix known only at run time: the eigenvalues as
// runtime_eigenvalues bounds them, each with a unit eigenvector whose
// residual stays within lapack_tolerance S of zero (LAPACK's pair is exact
// for a matrix within rounding of m). A real eigenvalue's eigenvector is
// real, and the second of a conjugate pair has the conjugate of the first's;
// the phase LAPACK picks is left free.
exprt numpy_call_expr::runtime_eigen_pairs(
  const std::vector<std::vector<exprt>> &m)
{
  const std::size_t n = m.size();
  const std::vector<std::pair<exprt, exprt>> spectrum = runtime_spectrum(m);
  const exprt tolerance = from_double(lapack_tolerance, double_type());
  const exprt scale = entry_scale(m);
  const exprt residual =
    within_floor(product({from_double(2.0, double_type()), tolerance, scale}));
  const exprt zero = from_double(0.0, double_type());
  std::vector<exprt> values;
  std::vector<std::vector<exprt>> columns;
  for (std::size_t k = 0; k < n; ++k)
  {
    const auto &[re, im] = spectrum[k];
    values.push_back(make_complex(re, im));
    std::vector<exprt> column;
    exprt::operandst real_vector, conjugate_vector;
    for (std::size_t i = 0; i < n; ++i)
    {
      const exprt x = lapack_value(0.0, INFINITY),
                  y = lapack_value(0.0, INFINITY);
      column.push_back(make_complex(x, y));
      real_vector.push_back(equality_exprt(y, zero));
      if (k > 0)
      {
        const exprt &before = columns[k - 1][i];
        conjugate_vector.push_back(and_exprt(
          equality_exprt(x, complex_part(before, "real")),
          equality_exprt(y, negate_double(complex_part(before, "imag")))));
      }
    }
    code_assumet real{
      or_exprt(not_exprt(equality_exprt(im, zero)), and_exprt(real_vector))};
    real.location() = converter_.get_location_from_decl(call_);
    converter_.add_instruction(real);
    if (k > 0)
    {
      const auto &[before_re, before_im] = spectrum[k - 1];
      code_assumet conjugate{or_exprt(
        not_exprt(and_exprt(
          and_exprt(
            equality_exprt(re, before_re),
            equality_exprt(im, negate_double(before_im))),
          binary_relation_exprt(before_im, ">", zero))),
        and_exprt(conjugate_vector))};
      conjugate.location() = real.location();
      converter_.add_instruction(conjugate);
    }
    columns.push_back(column);
  }
  return bound_eigen_tuple(
    m,
    values,
    columns,
    eigen_relation{
      residual,
      within_floor(product({from_double(2.0, double_type()), tolerance})),
      any_not_finite({residual, product({scale, scale})})});
}

// svd(compute_uv=False) of a 2x2 matrix known only at run time: LAPACK's
// singular values are those of a matrix within rounding of m, so the sum of
// their squares and their product are within lapack_tolerance S^2 of the
// squared Frobenius norm and |det m|, S the sum of the entries' magnitudes.
exprt numpy_call_expr::runtime_singular_values(
  const std::vector<std::vector<exprt>> &m)
{
  raise_linalg(
    "LinAlgError", "SVD did not converge", not_exprt(entries_finite(m)));
  const exprt &a = m[0][0], &b = m[0][1], &c = m[1][0], &d = m[1][1];
  const exprt scale = entry_scale(m);
  const exprt bound = within_floor(product(
    {from_double(4.0 * lapack_tolerance, double_type()), scale, scale}));
  std::vector<exprt> entries;
  for (const auto &row : m)
    entries.insert(entries.end(), row.begin(), row.end());
  const exprt squares = dot_double(entries, entries);
  const exprt det = abs_double(
    ieee_op("ieee_sub", ieee_op("ieee_mul", a, d), ieee_op("ieee_mul", b, c)));
  const exprt excused = any_not_finite({bound, squares, det});
  const std::vector<exprt> sigmas = {
    lapack_value(0.0, INFINITY), lapack_value(0.0, INFINITY)};
  assume_singular_order(sigmas);
  assume_near(
    ieee_op("ieee_sub", dot_double(sigmas, sigmas), squares), bound, excused);
  assume_near(
    ieee_op("ieee_sub", ieee_op("ieee_mul", sigmas[0], sigmas[1]), det),
    bound,
    excused);
  return double_array(sigmas);
}

// The k x k minors of m (rows and columns in increasing order).
static std::vector<exprt>
minors_of(const std::vector<std::vector<exprt>> &m, std::size_t k)
{
  const std::size_t rows = m.size(), cols = m[0].size();
  std::vector<exprt> minors;
  std::vector<bool> row_pick(rows, false), col_pick(cols, false);
  std::fill(row_pick.begin(), row_pick.begin() + k, true);
  do
  {
    std::fill(col_pick.begin(), col_pick.end(), false);
    std::fill(col_pick.begin(), col_pick.begin() + k, true);
    do
    {
      std::vector<std::vector<exprt>> sub;
      for (std::size_t i = 0; i < rows; ++i)
      {
        if (!row_pick[i])
          continue;
        sub.emplace_back();
        for (std::size_t j = 0; j < cols; ++j)
          if (col_pick[j])
            sub.back().push_back(m[i][j]);
      }
      minors.push_back(cofactor_terms(sub).first);
    } while (std::prev_permutation(col_pick.begin(), col_pick.end()));
  } while (std::prev_permutation(row_pick.begin(), row_pick.end()));
  return minors;
}

static exprt element(const exprt &array, std::size_t i)
{
  return index_exprt(
    array, from_integer(i, size_type()), array.type().subtype());
}

static exprt summed(const std::vector<exprt> &terms)
{
  exprt sum = terms.front();
  for (std::size_t k = 1; k < terms.size(); ++k)
    sum = ieee_op("ieee_add", sum, terms[k]);
  return sum;
}

// u[i][0] * s[0] * vh[0][j] + ... over the first k singular values, as a
// program spells A[i][j] reconstructed from svd's (U, S, Vh).
static exprt reconstructed_entry(
  const std::array<exprt, 3> &factors,
  std::size_t i,
  std::size_t j,
  std::size_t k)
{
  std::vector<exprt> terms;
  for (std::size_t l = 0; l < k; ++l)
    terms.push_back(ieee_op(
      "ieee_mul",
      ieee_op(
        "ieee_mul", element(element(factors[0], i), l), element(factors[1], l)),
      element(element(factors[2], l), j)));
  return summed(terms);
}

// The sum of the products of columns a and b of U (`columns`), or of rows a
// and b of Vh, each `length` long.
static exprt factor_product(
  const exprt &factor,
  std::size_t a,
  std::size_t b,
  std::size_t length,
  bool columns)
{
  std::vector<exprt> terms;
  for (std::size_t i = 0; i < length; ++i)
    terms.push_back(
      columns ? ieee_op(
                  "ieee_mul",
                  element(element(factor, i), a),
                  element(element(factor, i), b))
              : ieee_op(
                  "ieee_mul",
                  element(element(factor, a), i),
                  element(element(factor, b), i)));
  return summed(terms);
}

// The singular values of a matrix known only at run time, up to 3x3 and
// other than 2x2: LAPACK's are those of a matrix within lapack_tolerance S
// of m (S the sum of the entries' magnitudes), so by Cauchy-Binet the
// elementary symmetric functions of their squares are within 36, 144 and 72
// times lapack_tolerance S^2, S^4 and S^6 of the sums of the squared 1x1,
// 2x2 and 3x3 minors (twice the first-order perturbation). Each is at most
// 2S, and they are non-negative and descending.
exprt numpy_call_expr::runtime_singular_values_of(
  const std::vector<std::vector<exprt>> &m)
{
  raise_linalg(
    "LinAlgError", "SVD did not converge", not_exprt(entries_finite(m)));
  const std::size_t k = std::min(m.size(), m[0].size());
  const exprt tolerance = from_double(lapack_tolerance, double_type());
  const exprt scale = entry_scale(m);
  const exprt squared = product({scale, scale});
  std::vector<exprt> sigmas;
  for (std::size_t j = 0; j < k; ++j)
    sigmas.push_back(lapack_value(0.0, INFINITY));
  assume_singular_order(sigmas);
  const exprt excused = any_not_finite(
    {product({from_double(1e3, double_type()), squared, squared, squared})});
  exprt::operandst within;
  for (const exprt &sigma : sigmas)
    within.push_back(
      binary_relation_exprt(sigma, "<=", ieee_op("ieee_add", scale, scale)));
  code_assumet bounded{or_exprt(excused, and_exprt(within))};
  bounded.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(bounded);
  const double factors[] = {36.0, 144.0, 72.0};
  exprt power = squared;
  for (std::size_t order = 1; order <= k; ++order)
  {
    exprt target = nil_exprt(), symmetric = nil_exprt();
    for (const exprt &minor : minors_of(m, order))
    {
      const exprt term = ieee_op("ieee_mul", minor, minor);
      target = target.is_nil() ? term : ieee_op("ieee_add", target, term);
    }
    std::vector<bool> pick(k, false);
    std::fill(pick.begin(), pick.begin() + order, true);
    do
    {
      std::vector<exprt> chosen;
      for (std::size_t j = 0; j < k; ++j)
        if (pick[j])
          chosen.push_back(sigmas[j]);
      const exprt root = product(chosen);
      const exprt term = ieee_op("ieee_mul", root, root);
      symmetric =
        symmetric.is_nil() ? term : ieee_op("ieee_add", symmetric, term);
    } while (std::prev_permutation(pick.begin(), pick.end()));
    assume_near(
      ieee_op("ieee_sub", symmetric, target),
      within_floor(product(
        {from_double(factors[order - 1], double_type()), tolerance, power})),
      excused);
    power = product({power, squared});
  }
  return double_array(sigmas);
}

// The square matrix numpy.linalg reads with hermitian=True: the lower
// triangle mirrored.
template <typename T>
static std::vector<std::vector<T>> mirrored_lower(std::vector<std::vector<T>> m)
{
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = i + 1; j < m.size(); ++j)
      m[i][j] = m[j][i];
  return m;
}

// svd(hermitian=True, compute_uv=False) of a square matrix known only at run
// time: the singular values of the lower triangle mirrored, which is what
// eigvalsh reads. eigvalsh raises nothing for a non-finite triangle and
// returns NaN or arbitrary values, so those are any values.
exprt numpy_call_expr::runtime_hermitian_values(
  const std::vector<std::vector<exprt>> &m)
{
  std::vector<std::vector<exprt>> lower = mirrored_lower(m);
  const exprt finite = entries_finite(lower);
  for (auto &row : lower)
    for (exprt &entry : row)
      entry = if_exprt(finite, entry, gen_zero(entry.type()));
  const exprt values = m.size() == 2 ? runtime_singular_values(lower)
                                     : runtime_singular_values_of(lower);
  return if_exprt(finite, values, nondet_value(values.type(), "$linalg$"));
}

// svd's (U, S, Vh) of a matrix known only at run time, up to 3x3: S as
// runtime_singular_values_of bounds it, and factors whose entries LAPACK's
// backward stability ties to m: U[:, :k] diag(S) Vh[:k, :] within
// 4 lapack_tolerance S of m entry by entry, and the columns of U and the
// rows of Vh orthonormal within 2 lapack_tolerance (n u for LAPACK, plus
// rounding). The signs and the completing vectors are left free.
exprt numpy_call_expr::runtime_svd_factors(
  const std::vector<std::vector<exprt>> &m)
{
  const std::size_t rows = m.size(), cols = m[0].size();
  const std::size_t k = std::min(rows, cols);
  const bool full = svd_flag("full_matrices", true);
  const exprt s = stored(runtime_singular_values_of(m));
  const auto factor = [&](std::size_t r, std::size_t c) {
    std::vector<exprt> out_rows;
    for (std::size_t i = 0; i < r; ++i)
    {
      std::vector<exprt> row;
      for (std::size_t j = 0; j < c; ++j)
        row.push_back(lapack_value(0.0, INFINITY));
      out_rows.push_back(double_array(row));
    }
    return stored(double_array(out_rows));
  };
  const std::array<exprt, 3> factors = {
    factor(rows, full ? rows : k), s, factor(full ? cols : k, cols)};
  const exprt tolerance = from_double(lapack_tolerance, double_type());
  const exprt scale = entry_scale(m);
  const exprt reconstruction =
    within_floor(product({from_double(4.0, double_type()), tolerance, scale}));
  const exprt excused =
    any_not_finite({reconstruction, product({scale, scale})});
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < cols; ++j)
      assume_near(
        ieee_op("ieee_sub", reconstructed_entry(factors, i, j, k), m[i][j]),
        reconstruction,
        excused);
  const exprt unit =
    within_floor(product({from_double(2.0, double_type()), tolerance}));
  const exprt one = from_double(1.0, double_type());
  for (bool columns : {true, false})
  {
    const std::size_t count = full ? (columns ? rows : cols) : k;
    for (std::size_t a = 0; a < count; ++a)
      for (std::size_t b = a; b < count; ++b)
      {
        const exprt sum = factor_product(
          columns ? factors[0] : factors[2],
          a,
          b,
          columns ? rows : cols,
          columns);
        assume_near(
          a == b ? ieee_op("ieee_sub", sum, one) : sum, unit, false_exprt());
      }
  }
  return linalg_tuple({factors[0], factors[1], factors[2]});
}

// The real matrix of a constant operand: det and inv check its order too.
static std::vector<std::vector<double>> constant_matrix(
  const std::string &function,
  const std::vector<std::vector<scalar_value>> &matrix)
{
  if (function == "det" || function == "inv")
    return checked_square_matrix(function, matrix);
  for (const auto &row : matrix)
    for (const auto &value : row)
      if (value.is_complex)
        throw std::runtime_error(
          "TypeError: numpy.linalg." + function +
          " does not support complex-valued matrices");
  return real_matrix(matrix);
}

// The diagnostic for an operand no numpy.linalg route can read.
[[noreturn]] static void reject_linalg_operand(const std::string &function)
{
  throw std::runtime_error(
    "TypeError: numpy.linalg." + function + " requires a real numeric matrix");
}

// det, inv, eig, eigvals or svd of one operand: a shape NumPy refuses raises
// its exception, a constant matrix takes the exact or bounded route, and one
// known only at run time the run-time route.
exprt numpy_call_expr::linalg_unary(
  const std::string &function,
  const std::function<void(nlohmann::json &)> &resolve)
{
  nlohmann::json arg = call_["args"][0];
  resolve(arg);
  unwrap_linalg_operand(arg);
  const bool square = function != "svd" || svd_flag("hermitian", false);
  if (const std::optional<linalg_fault> fault = literal_fault(arg, square))
    return raise_linalg_fault(fault->type, fault->message);
  std::vector<std::vector<scalar_value>> matrix;
  if (try_extract_scalar_2d_list(arg, matrix))
    return (function == "eig" || function == "eigvals") && has_complex(matrix)
             ? complex_input_spectrum(
                 complex_matrix_of(matrix), function == "eig")
             : constant_linalg(function, constant_matrix(function, matrix));
  if (contains_string_constant(arg))
    reject_linalg_operand(function);
  std::optional<std::vector<int>> shape;
  const std::vector<std::vector<exprt>> m =
    runtime_entries(call_["args"][0], shape);
  if (!shape)
    reject_linalg_operand(function);
  if (const std::optional<linalg_fault> fault = shape_fault(*shape, square))
    return raise_linalg_fault(fault->type, fault->message);
  return runtime_linalg(function, m);
}

runtime_route
numpy_call_expr::runtime_route_of(const std::string &function) const
{
  if (function == "det")
    return runtime_route::det;
  if (function == "inv" || function == "solve")
    return runtime_route::inverse;
  if (function == "eigvals")
    return runtime_route::eigenvalues;
  if (function == "eig")
    return runtime_route::eigen_pairs;
  if (function == "svd")
    return svd_values_only() ? runtime_route::singular_values
                             : runtime_route::svd_factors;
  throw std::runtime_error(
    "TypeError: numpy.linalg." + function + " has no run-time route");
}

// The largest order of a run-time matrix any route models.
constexpr std::size_t largest_runtime_order = 3;

// The run-time routes, each over matrices of its own bounded order.
exprt numpy_call_expr::runtime_linalg(
  const std::string &function,
  const std::vector<std::vector<exprt>> &m,
  const std::vector<exprt> &b)
{
  if (m.empty())
    reject_linalg_operand(function);
  const runtime_route route = runtime_route_of(function);
  const std::string limit = std::to_string(largest_runtime_order);
  if (std::max(m.size(), m[0].size()) > largest_runtime_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function +
      " supports only run-time matrices up to " + limit + "x" + limit);
  if (route == runtime_route::det)
    return symbolic_det(m);
  if (route == runtime_route::inverse)
    return runtime_inverse(m, b);
  return runtime_decomposition(route, function, m);
}

// The eigenvalues of a square matrix known only at run time, as (real, imag)
// pairs, from the relations its order has.
std::vector<std::pair<exprt, exprt>>
numpy_call_expr::runtime_spectrum(const std::vector<std::vector<exprt>> &m)
{
  return m.size() == 2 ? runtime_eigenvalues(m) : runtime_eigenvalues_3x3(m);
}

// eig, eigvals and svd of a matrix known only at run time, of an order
// runtime_linalg accepted for `route`.
exprt numpy_call_expr::runtime_decomposition(
  runtime_route route,
  const std::string &function,
  const std::vector<std::vector<exprt>> &m)
{
  if (route == runtime_route::svd_factors)
  {
    if (svd_flag("hermitian", false))
      throw std::runtime_error(
        "TypeError: numpy.linalg.svd(hermitian=True) factors require "
        "constant real matrices");
    return runtime_svd_factors(m);
  }
  if (route == runtime_route::singular_values && svd_flag("hermitian", false))
    return runtime_hermitian_values(m);
  if (route == runtime_route::singular_values)
    return m.size() == 2 && m[0].size() == 2 ? runtime_singular_values(m)
                                             : runtime_singular_values_of(m);
  if (m.size() == 1)
    throw std::runtime_error(
      "TypeError: numpy.linalg." + function +
      " of a run-time matrix supports only 2x2 and 3x3 matrices");
  if (route == runtime_route::eigen_pairs)
    return runtime_eigen_pairs(m);
  std::vector<exprt> values;
  for (const auto &[re, im] : runtime_spectrum(m))
    values.push_back(make_complex(re, im));
  return complex_array(values);
}

exprt numpy_call_expr::constant_linalg(
  const std::string &function,
  const std::vector<std::vector<double>> &m)
{
  if (function == "inv")
    return linalg_inverse(m);
  if (function != "det")
    return linalg_decomposition(function, m);
  if (const std::optional<double> computed = exact_det(m))
    return lapack_value(*computed, 0.0);
  if (structurally_singular(m))
    return lapack_value(0.0, 0.0);
  const double exact = cofactor_det(m);
  return lapack_value(exact, det_radius(m, exact));
}

namespace
{
// The fault NumPy's solve raises for its right-hand side.
std::optional<linalg_fault>
solve_rhs_fault(const std::vector<int> &shape, std::size_t n)
{
  if (shape.empty())
    return linalg_fault{
      "ValueError",
      "solve: Input operand 1 does not have enough dimensions (has 0, gufunc "
      "core with signature (m,m),(m,n)->(m,n) requires 2)"};
  if (shape.size() > 2)
    throw std::runtime_error(
      "TypeError: numpy.linalg.solve supports only 1D or 2D right-hand "
      "sides");
  const bool matches = static_cast<std::size_t>(shape[0]) == n;
  if (matches && shape.size() == 2 && shape[1] == 0)
    throw std::runtime_error(
      "TypeError: numpy.linalg.solve of a right-hand side with no columns is "
      "not supported");
  if (matches)
    return std::nullopt;
  if (shape.size() == 2)
    return linalg_fault{
      "ValueError",
      "solve: Input operand 1 has a mismatch in its core dimension 0, with "
      "gufunc signature (m,m),(m,n)->(m,n) (size " +
        std::to_string(shape[0]) + " is different from " + std::to_string(n) +
        ")"};
  return linalg_fault{
    "ValueError",
    "solve1: Input operand 1 has a mismatch in its core dimension 0, with "
    "gufunc signature (m,m),(m)->(m) (size " +
      std::to_string(shape[0]) + " is different from " + std::to_string(n) +
      ")"};
}
} // namespace

static std::vector<double> real_parts(const std::vector<scalar_value> &values)
{
  std::vector<double> parts;
  for (const scalar_value &value : values)
    parts.push_back(value.value.real());
  return parts;
}

// solve(a, b), with a 1D or 2D b: both operands are evaluated before a shape
// NumPy refuses raises, the matrix's faults first.
exprt numpy_call_expr::linalg_solve_call(
  const nlohmann::json &original_a,
  const nlohmann::json &original_b,
  nlohmann::json a,
  nlohmann::json b)
{
  unwrap_linalg_operand(a);
  unwrap_linalg_operand(b);
  const std::optional<linalg_fault> literal = literal_fault(a, true);
  std::vector<std::vector<scalar_value>> matrix;
  std::vector<scalar_value> rhs;
  if (literal)
  {
    std::optional<std::vector<int>> b_shape;
    runtime_entries(original_b, b_shape);
    return raise_linalg_fault(literal->type, literal->message);
  }
  if (!try_extract_scalar_2d_list(a, matrix))
    return runtime_solve(original_a, original_b);
  const std::vector<std::vector<double>> real =
    checked_square_matrix("solve", matrix);
  if (try_extract_scalar_1d_list(b, rhs))
  {
    if (
      const std::optional<linalg_fault> fault =
        solve_rhs_fault({static_cast<int>(rhs.size())}, real.size()))
      return raise_linalg_fault(fault->type, fault->message);
    return linalg_solve("solve", real, real_parts(rhs));
  }
  std::vector<std::vector<scalar_value>> rhs_matrix;
  if (!try_extract_scalar_2d_list(b, rhs_matrix))
    return runtime_solve(original_a, original_b);
  if (
    const std::optional<linalg_fault> fault = solve_rhs_fault(
      {static_cast<int>(rhs_matrix.size()),
       rhs_matrix.empty() ? 0 : static_cast<int>(rhs_matrix.front().size())},
      real.size()))
    return raise_linalg_fault(fault->type, fault->message);
  std::vector<std::vector<double>> real_rhs;
  for (const auto &row : rhs_matrix)
    real_rhs.push_back(real_parts(row));
  return linalg_solve_matrix(real, real_rhs);
}

// solve over operands known only at run time.
exprt numpy_call_expr::runtime_solve(
  const nlohmann::json &original_a,
  const nlohmann::json &original_b)
{
  std::optional<std::vector<int>> a_shape, b_shape;
  const std::vector<std::vector<exprt>> m =
    runtime_entries(original_a, a_shape);
  const std::vector<std::vector<exprt>> v =
    runtime_entries(original_b, b_shape);
  if (!a_shape)
    reject_linalg_operand("solve");
  std::optional<linalg_fault> fault = shape_fault(*a_shape, true);
  if (!fault && b_shape)
    fault = solve_rhs_fault(*b_shape, m.size());
  if (fault)
    return raise_linalg_fault(fault->type, fault->message);
  if (!b_shape)
    reject_linalg_operand("solve");
  if (b_shape->size() == 2)
  {
    std::vector<exprt> columns;
    for (std::size_t j = 0; j < v.front().size(); ++j)
    {
      std::vector<exprt> column;
      for (const auto &row : v)
        column.push_back(row[j]);
      columns.push_back(runtime_linalg("solve", m, column));
    }
    return column_matrix(columns, m.size());
  }
  return runtime_linalg("solve", m, v.front());
}

// norm of a vector, or the Frobenius norm of a matrix, with entries known
// only at run time: the infinity norms are exact, and the sums the others
// take are rounded relative to their value.
exprt numpy_call_expr::symbolic_norm(
  const nlohmann::json &arg,
  norm_order order)
{
  std::optional<std::vector<int>> shape;
  const std::vector<std::vector<exprt>> m = runtime_entries(arg, shape);
  const std::size_t rank = shape.value_or(std::vector<int>()).size();
  static const std::set<norm_order> vector_orders = {
    norm_order::l1, norm_order::positive_inf, norm_order::negative_inf};
  if (rank == 2 && spectral_norm_orders.count(order))
    return runtime_spectral_norm(m, order);
  const bool sum_of_squares =
    order == norm_order::none ||
    order == (rank == 1 ? norm_order::l2 : norm_order::frobenius);
  const bool vector_order = vector_orders.count(order) > 0;
  if (m.empty() || !(sum_of_squares || (rank == 1 && vector_order)))
    throw std::runtime_error(
      "TypeError: numpy.linalg.norm currently supports only constant "
      "numeric arrays");
  std::vector<exprt> magnitudes;
  for (const auto &row : m)
    for (const exprt &entry : row)
      magnitudes.push_back(abs_double(entry));
  if (order == norm_order::positive_inf || order == norm_order::negative_inf)
    return extreme_magnitude(
      magnitudes, order == norm_order::positive_inf ? ">" : "<");
  const exprt value = sum_of_magnitudes(magnitudes, sum_of_squares);
  return within_radius(
    value,
    ieee_op("ieee_mul", from_double(lapack_tolerance, double_type()), value));
}

// norm(ord=2, -2 or 'nuc') of a matrix known only at run time: the largest,
// the smallest or the sum of the run-time singular values, which raise
// NumPy's LinAlgError for a non-finite matrix.
exprt numpy_call_expr::runtime_spectral_norm(
  const std::vector<std::vector<exprt>> &m,
  norm_order order)
{
  if (m.empty())
    throw std::runtime_error(
      "TypeError: numpy.linalg.norm currently supports only constant "
      "numeric arrays");
  if (std::max(m.size(), m[0].size()) > largest_runtime_order)
    throw std::runtime_error(
      "TypeError: numpy.linalg.norm orders 2, -2 and 'nuc' support only "
      "run-time matrices up to 3x3");
  return spectral_norm(
    stored(runtime_decomposition(runtime_route::singular_values, "norm", m)),
    std::min(m.size(), m[0].size()),
    order);
}

// The largest, the smallest or the sum of the k singular values s.
exprt numpy_call_expr::spectral_norm(
  const exprt &s,
  std::size_t k,
  norm_order order)
{
  if (order != norm_order::nuclear)
    return element(s, order == norm_order::l2 ? 0 : k - 1);
  exprt sum = element(s, 0);
  for (std::size_t j = 1; j < k; ++j)
    sum = ieee_op("ieee_add", sum, element(s, j));
  return sum;
}

namespace
{
struct norm_request
{
  norm_order order = norm_order::none;
  double power = 0.0;
  std::optional<long long> axis;
  std::optional<std::pair<long long, long long>> axes;
  bool keepdims = false;
};
} // namespace

static norm_request parse_norm_request(const nlohmann::json &call)
{
  norm_request request;
  if (call["args"].size() == 2)
    request.order = parse_norm_order(call["args"][1], request.power);
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
  {
    const std::string arg = kw.value("arg", "");
    numeric_value value;
    if (arg == "ord")
      request.order = parse_norm_order(kw["value"], request.power);
    else if (arg == "keepdims")
      request.keepdims = kw["value"].value("value", nlohmann::json()) == true;
    else if (arg == "axis" && try_extract_numeric_constant(kw["value"], value))
      request.axis = value.int_value;
    else if (arg == "axis" && kw["value"].value("_type", "") == "Tuple")
    {
      std::vector<long long> axes;
      for (const auto &axis : kw["value"]["elts"])
      {
        if (!try_extract_numeric_constant(axis, value))
          throw std::runtime_error(
            "TypeError: numpy.linalg.norm axis must contain constant "
            "integers");
        axes.push_back(value.int_value);
      }
      if (axes.size() == 1)
        request.axis = axes[0];
      else if (axes.size() == 2)
        request.axes = {{axes[0], axes[1]}};
      else
        throw std::runtime_error(
          "ValueError: Improper number of dimensions to norm.");
    }
    else if (arg != "axis" || !kw["value"]["value"].is_null())
      throw std::runtime_error(
        "TypeError: numpy.linalg.norm keyword '" + arg + "' is not supported");
  }
  return request;
}

// A norm and whether every implementation computes it exactly.
struct norm_value
{
  double value;
  bool exact;
};

// Whether non-negative terms sum exactly in any order: every partial sum
// is a multiple of the smallest term's last bit below 2^53 of them.
static bool exact_nonnegative_sum(const std::vector<double> &terms)
{
  int lowest = INT_MAX;
  double sum = 0.0;
  for (double term : terms)
  {
    sum += term;
    if (term == 0.0)
      continue;
    int exponent = 0;
    const auto mantissa = static_cast<unsigned long long>(
      std::ldexp(std::frexp(term, &exponent), 53));
    lowest = std::min(lowest, exponent - 53 + std::countr_zero(mantissa));
  }
  return std::isfinite(sum) &&
         (lowest == INT_MAX || sum < std::ldexp(1.0, lowest + 53));
}

// sqrt of the sum of the squares, exact when the squares, their sum and the
// square root are.
static norm_value two_norm(const std::vector<double> &v)
{
  std::vector<double> squares;
  bool exact = true;
  for (double value : v)
  {
    squares.push_back(value * value);
    exact = exact && std::fma(value, value, -squares.back()) == 0.0;
  }
  const double sum = std::accumulate(squares.begin(), squares.end(), 0.0);
  const double root = std::sqrt(sum);
  exact = exact && exact_nonnegative_sum(squares) &&
          std::fma(root, root, -sum) == 0.0;
  return {root, exact};
}

// NumPy's sum(|x|**p)**(1/p) of a vector, and for p = 0 its count of
// non-zero entries. Each power and 1/p are within an ulp u and n
// non-negative terms sum within n u, errors the root divides by |p|, and the
// root adds its own u, so NumPy's value and this one are each within
// (n + 4 + |ln sum|) u / |p| + u of the exact norm while every non-zero term,
// the sum and the root are normal. A zero entry makes a negative
// order's norm exactly 0.
static norm_value power_norm(const std::vector<double> &v, double p)
{
  if (p == 0.0)
    return {
      static_cast<double>(v.size() - std::count(v.begin(), v.end(), 0.0)),
      true};
  bool normal = true;
  std::vector<double> terms;
  for (double x : v)
  {
    terms.push_back(std::pow(std::fabs(x), p));
    normal = normal && (x == 0.0 || std::isnormal(terms.back()));
  }
  if (p < 0.0 && std::count(v.begin(), v.end(), 0.0) > 0)
    return {0.0, true};
  const double sum = std::accumulate(terms.begin(), terms.end(), 0.0);
  if (sum == 0.0)
    return {0.0, true};
  const double value = std::pow(sum, 1.0 / p);
  const double error =
    (static_cast<double>(v.size()) + 4.0 + std::fabs(std::log(sum))) *
      (DBL_EPSILON / 2) / std::fabs(p) +
    DBL_EPSILON / 2;
  if (
    !normal || !std::isnormal(value) || sum > DBL_MAX / 2 ||
    2.0 * error > lapack_tolerance)
    throw std::runtime_error(
      "TypeError: numpy.linalg.norm cannot bound this vector's power norm");
  return {value, false};
}

static norm_value
vector_norm(const std::vector<double> &v, norm_order order, double power)
{
  if (order == norm_order::frobenius || order == norm_order::nuclear)
    throw std::runtime_error(
      std::string("ValueError: Invalid norm order '") +
      (order == norm_order::nuclear ? "nuc" : "fro") + "' for vectors");
  if (v.empty() || order == norm_order::none || order == norm_order::l2)
    return two_norm(v);
  std::vector<double> magnitudes;
  for (double value : v)
    magnitudes.push_back(std::fabs(value));
  if (order == norm_order::l1)
    return {
      std::accumulate(magnitudes.begin(), magnitudes.end(), 0.0),
      exact_nonnegative_sum(magnitudes)};
  if (order == norm_order::positive_inf)
    return {*std::max_element(magnitudes.begin(), magnitudes.end()), true};
  if (order == norm_order::negative_inf)
    return {*std::min_element(magnitudes.begin(), magnitudes.end()), true};
  if (
    order == norm_order::minus_one || order == norm_order::minus_two ||
    order == norm_order::power)
    return power_norm(v, power);
  throw std::runtime_error(
    "TypeError: numpy.linalg.norm order is not supported");
}

// The largest or smallest absolute sum of a column (by_rows false) or a row.
static norm_value absolute_sum_extreme(
  const std::vector<std::vector<double>> &m,
  bool by_rows,
  bool largest)
{
  std::vector<std::vector<double>> lines(by_rows ? m.size() : m.front().size());
  for (std::size_t i = 0; i < m.size(); ++i)
    for (std::size_t j = 0; j < m[i].size(); ++j)
      lines[by_rows ? i : j].push_back(std::fabs(m[i][j]));
  std::vector<double> sums;
  bool exact = true;
  for (const auto &line : lines)
  {
    sums.push_back(std::accumulate(line.begin(), line.end(), 0.0));
    exact = exact && exact_nonnegative_sum(line);
  }
  return {
    largest ? *std::max_element(sums.begin(), sums.end())
            : *std::min_element(sums.begin(), sums.end()),
    exact};
}

static norm_value
matrix_norm(const std::vector<std::vector<double>> &m, norm_order order)
{
  if (order == norm_order::none || order == norm_order::frobenius)
  {
    std::vector<double> entries;
    for (const auto &row : m)
      entries.insert(entries.end(), row.begin(), row.end());
    return two_norm(entries);
  }
  if (order == norm_order::l1 || order == norm_order::minus_one)
    return absolute_sum_extreme(m, false, order == norm_order::l1);
  if (order == norm_order::positive_inf || order == norm_order::negative_inf)
    return absolute_sum_extreme(m, true, order == norm_order::positive_inf);
  throw std::runtime_error("ValueError: Invalid norm order for matrices.");
}

// A constant matrix's norm. Orders 2, -2 and 'nuc' read singular_values,
// whose rounding scales with the Frobenius norm: a radius relative to the
// result itself would make a singular matrix's -2 norm exactly 0.
exprt numpy_call_expr::constant_matrix_norm(
  const std::vector<std::vector<double>> &m,
  norm_order order)
{
  if (spectral_norm_orders.count(order))
    return spectral_norm(
      stored(singular_values(m)), std::min(m.size(), m[0].size()), order);
  return bounded_norm(matrix_norm(m, order));
}

// The norms along `axis` of a matrix: of each column for axis 0, of each row
// for axis 1.
static std::vector<norm_value> axis_norms(
  const std::vector<std::vector<double>> &m,
  long long axis,
  norm_order order,
  double power)
{
  std::vector<std::vector<double>> lines;
  for (std::size_t k = 0; k < (axis == 0 ? m.front().size() : m.size()); ++k)
  {
    lines.emplace_back();
    for (std::size_t i = 0; i < (axis == 0 ? m.size() : m[k].size()); ++i)
      lines.back().push_back(axis == 0 ? m[i][k] : m[k][i]);
  }
  std::vector<norm_value> norms;
  for (const auto &line : lines)
    norms.push_back(vector_norm(line, order, power));
  return norms;
}

// The constant numeric array norm reads, as rows of one row for a vector;
// nullopt when it is not constant.
static std::optional<std::vector<std::vector<double>>>
constant_norm_operand(const nlohmann::json &arg, std::size_t &rank)
{
  std::vector<scalar_value> values_1d;
  std::vector<std::vector<scalar_value>> values_2d;
  if (try_extract_scalar_1d_list(arg, values_1d))
  {
    rank = 1;
    values_2d = {values_1d};
  }
  else if (try_extract_scalar_2d_list(arg, values_2d) && !values_2d.empty())
    rank = 2;
  else
    return std::nullopt;
  for (const auto &row : values_2d)
    for (const auto &value : row)
      if (value.is_complex)
        throw std::runtime_error(
          "TypeError: numpy.linalg.norm does not support complex values");
  return real_matrix(values_2d);
}

// `axis` counted from the front, or NumPy's AxisError when it is out of
// bounds; 0 when there is none.
static long long
checked_norm_axis(const std::optional<long long> &axis, std::size_t rank)
{
  if (!axis)
    return 0;
  const long long front =
    *axis < 0 ? *axis + static_cast<long long>(rank) : *axis;
  if (front < 0 || front >= static_cast<long long>(rank))
    throw std::runtime_error(
      "AxisError: axis " + std::to_string(*axis) +
      " is out of bounds for array of dimension " + std::to_string(rank));
  return front;
}

// numpy.linalg.norm of a constant vector or matrix, along an axis or not,
// with its keepdims shape; of an array known only at run time, whole.
exprt numpy_call_expr::linalg_norm(
  const std::function<void(nlohmann::json &)> &unwrap)
{
  if (call_["args"].empty() || call_["args"].size() > 2)
    throw std::runtime_error(
      "TypeError: numpy.linalg.norm expects an array and optional order");
  const norm_request request = parse_norm_request(call_);
  nlohmann::json arg = call_["args"][0];
  unwrap(arg);
  scalar_value scalar;
  if (try_extract_scalar_constant(arg, scalar))
    return from_double(std::abs(scalar.value.real()), double_type());
  std::size_t rank = 0;
  const auto m = constant_norm_operand(arg, rank);
  if (!m)
  {
    if (request.axis || request.axes || request.keepdims)
      throw std::runtime_error(
        "TypeError: numpy.linalg.norm of a run-time array supports neither "
        "axis nor keepdims");
    return symbolic_norm(call_["args"][0], request.order);
  }
  if (request.axes)
    return linalg_norm_axes(
      *m, rank, *request.axes, request.order, request.keepdims);
  const long long axis = checked_norm_axis(request.axis, rank);
  if (rank == 2 && request.axis)
    return linalg_norm_axis(
      *m, axis, request.order, request.power, request.keepdims);
  const exprt value =
    rank == 1
      ? bounded_norm(vector_norm(m->front(), request.order, request.power))
      : constant_matrix_norm(*m, request.order);
  if (!request.keepdims)
    return value;
  return norm_array({{value}}, rank == 2);
}

exprt numpy_call_expr::linalg_norm_axes(
  const std::vector<std::vector<double>> &matrix,
  std::size_t rank,
  const std::pair<long long, long long> &axes,
  norm_order order,
  bool keepdims)
{
  // Two distinct axes in bounds leave rank 2.
  const long long first = checked_norm_axis(axes.first, rank);
  const long long second = checked_norm_axis(axes.second, rank);
  if (first == second)
    throw std::runtime_error("ValueError: Duplicate axes given.");
  // axis=(1, 0) takes the norm of the transpose, whose column sums are the
  // rows'.
  static const std::map<norm_order, norm_order> transposed = {
    {norm_order::l1, norm_order::positive_inf},
    {norm_order::positive_inf, norm_order::l1},
    {norm_order::minus_one, norm_order::negative_inf},
    {norm_order::negative_inf, norm_order::minus_one}};
  const auto swapped = transposed.find(order);
  if (first > second && swapped != transposed.end())
    order = swapped->second;
  const exprt value = constant_matrix_norm(matrix, order);
  return keepdims ? norm_array({{value}}, true) : value;
}

exprt numpy_call_expr::linalg_norm_axis(
  const std::vector<std::vector<double>> &matrix,
  long long axis,
  norm_order order,
  double power,
  bool keepdims)
{
  std::vector<exprt> norms;
  for (const norm_value &norm : axis_norms(matrix, axis, order, power))
    norms.push_back(bounded_norm(norm));
  if (!keepdims || axis == 0)
    return norm_array({norms}, keepdims);
  std::vector<std::vector<exprt>> column;
  for (const exprt &norm : norms)
    column.push_back({norm});
  return norm_array(column, true);
}

// A rounded norm is within lapack_tolerance of the computed one; one every
// implementation computes exactly keeps its value.
exprt numpy_call_expr::bounded_norm(const norm_value &norm)
{
  return lapack_value(
    norm.value, norm.exact ? 0.0 : lapack_tolerance * norm.value);
}

// A norm array: the rows as a matrix, or the single row as a vector.
exprt numpy_call_expr::norm_array(
  const std::vector<std::vector<exprt>> &rows,
  bool as_matrix)
{
  std::vector<exprt> arrays;
  for (const auto &row : rows)
    arrays.push_back(double_array(row));
  const exprt result = as_matrix ? double_array(arrays) : arrays.front();
  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = result.type();
    converter_.update_symbol(*converter_.current_lhs);
  }
  return result;
}

// inv: exact when LU's factors are exact, otherwise rounded by about
// cond(A) * eps of the largest entry.
exprt numpy_call_expr::linalg_inverse(const std::vector<std::vector<double>> &m)
{
  try
  {
    return bounded_inverse(m);
  }
  catch (const singular_matrix_error &)
  {
    raise_singular_matrix();
    return lapack_matrix(
      std::vector<std::vector<double>>(m.size(), std::vector<double>(m.size())),
      0.0);
  }
}

// NumPy's LinAlgError for a singular matrix, raised where the call runs.
void numpy_call_expr::raise_singular_matrix()
{
  raise_linalg("LinAlgError", "Singular matrix", true_exprt());
}

// The exception `type` raised where the call runs, when `when` holds.
void numpy_call_expr::raise_linalg(
  const std::string &type,
  const std::string &message,
  const exprt &when)
{
  exprt raise =
    converter_.get_exception_handler().gen_exception_raise(type, message);
  raise.location() = converter_.get_location_from_decl(call_);
  code_expressiont raise_code(raise);
  raise_code.location() = raise.location();
  if (when.is_true())
  {
    converter_.add_instruction(raise_code);
    return;
  }
  code_ifthenelset guard;
  guard.cond() = when;
  guard.then_case() = raise_code;
  guard.location() = raise.location();
  converter_.add_instruction(guard);
}

// A shape fault raises before the function computes anything; the value
// returned only gives the unreachable assignment a type of the right form.
exprt numpy_call_expr::raise_linalg_fault(
  const std::string &type,
  const std::string &message)
{
  raise_linalg(type, message, true_exprt());
  // An array target keeps its type: the assignment is never reached.
  if (converter_.current_lhs && converter_.current_lhs->type().is_array())
    return nondet_value(converter_.current_lhs->type(), "$linalg$");
  const std::string &function = function_id_.get_function();
  const exprt zero = lapack_vector({0.0}, 0.0);
  const exprt square = lapack_matrix({{0.0}}, 0.0);
  if (function == "det")
    return from_double(0.0, double_type());
  if (function == "eigvals")
    return double_array(
      {make_complex(gen_zero(double_type()), gen_zero(double_type()))});
  if (function == "eig")
  {
    const exprt c =
      make_complex(gen_zero(double_type()), gen_zero(double_type()));
    return linalg_tuple({complex_array({c}), complex_columns({{c}})});
  }
  if (function == "svd")
    return svd_values_only() ? zero : linalg_tuple({square, zero, square});
  return function == "inv" ? square : zero;
}

exprt numpy_call_expr::bounded_inverse(
  const std::vector<std::vector<double>> &m)
{
  const std::size_t n = m.size();
  std::vector<std::vector<double>> inverse(n, std::vector<double>(n));
  for (std::size_t j = 0; j < n; ++j)
  {
    const std::optional<std::vector<double>> column =
      exact_solve(m, identity_matrix(n)[j]);
    if (!column)
    {
      inverse = gauss_jordan("inv", m, identity_matrix(n));
      return lapack_matrix(inverse, solve_radius(m, inverse, max_abs(inverse)));
    }
    for (std::size_t i = 0; i < n; ++i)
      inverse[i][j] = (*column)[i];
  }
  return lapack_matrix(inverse, 0.0);
}

// solve(A, b), exact or bounded as inv is.
exprt numpy_call_expr::linalg_solve(
  const std::string &function,
  const std::vector<std::vector<double>> &m,
  const std::vector<double> &b)
{
  try
  {
    return bounded_solve(function, m, b);
  }
  catch (const singular_matrix_error &)
  {
    raise_singular_matrix();
    return lapack_vector(std::vector<double>(b.size()), 0.0);
  }
}

exprt numpy_call_expr::linalg_solve_matrix(
  const std::vector<std::vector<double>> &m,
  const std::vector<std::vector<double>> &b)
{
  const std::size_t columns = b.empty() ? 0 : b.front().size();
  std::vector<exprt> solved;
  for (std::size_t column = 0; column < columns; ++column)
  {
    std::vector<double> rhs;
    for (const auto &row : b)
      rhs.push_back(row[column]);
    solved.push_back(linalg_solve("solve", m, rhs));
  }
  return column_matrix(solved, m.size());
}

// The matrix of `rows` rows whose columns are `columns`.
exprt numpy_call_expr::column_matrix(
  const std::vector<exprt> &columns,
  std::size_t rows)
{
  std::vector<exprt> result;
  for (std::size_t i = 0; i < rows; ++i)
  {
    std::vector<exprt> row;
    for (const exprt &column : columns)
      row.push_back(element(column, i));
    result.push_back(double_array(row));
  }
  return double_array(result);
}

exprt numpy_call_expr::bounded_solve(
  const std::string &function,
  const std::vector<std::vector<double>> &m,
  const std::vector<double> &b)
{
  if (const std::optional<std::vector<double>> computed = exact_solve(m, b))
    return lapack_vector(*computed, 0.0);
  std::vector<std::vector<double>> rhs;
  for (double value : b)
    rhs.push_back({value});
  std::vector<double> solution;
  for (const auto &row : gauss_jordan(function, m, rhs))
    solution.push_back(row[0]);
  const std::vector<std::vector<double>> inverse =
    gauss_jordan(function, m, identity_matrix(m.size()));
  return lapack_vector(solution, solve_radius(m, inverse, max_abs({solution})));
}

// Singular values are never negative and come in descending order.
void numpy_call_expr::assume_singular_order(const std::vector<exprt> &sigmas)
{
  exprt::operandst facts;
  for (std::size_t k = 0; k < sigmas.size(); ++k)
    facts.push_back(binary_relation_exprt(
      sigmas[k],
      ">=",
      k + 1 < sigmas.size() ? sigmas[k + 1] : from_double(0.0, double_type())));
  code_assumet ordered{and_exprt(facts)};
  ordered.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(ordered);
}

exprt numpy_call_expr::linalg_decomposition(
  const std::string &function,
  const std::vector<std::vector<double>> &m)
{
  for (const auto &row : m)
    for (double value : row)
      if (!std::isfinite(value))
        return raise_linalg_fault(
          "LinAlgError",
          function == "svd" ? "SVD did not converge"
                            : "Array must not contain infs or NaNs");
  if (function == "eig")
    return eigen_decomposition(m);
  if (function == "eigvals")
    return eigenvalues(m);
  const std::vector<std::vector<double>> read =
    svd_flag("hermitian", false) ? mirrored_lower(m) : m;
  return svd_values_only() ? singular_values(read) : svd_factors(read);
}

// The value of svd's boolean keyword `name` (the preprocessor binds the
// positional ones to their names), `fallback` when absent. Only a constant
// is read, so the keyword is evaluated once, at conversion.
bool numpy_call_expr::svd_flag(const std::string &name, bool fallback) const
{
  for (const auto &kw : call_.value("keywords", nlohmann::json::array()))
  {
    if (kw.value("arg", "") != name)
      continue;
    const nlohmann::json &value = kw["value"];
    if (
      value.value("_type", "") != "Constant" || !value.contains("value") ||
      !(value["value"].is_boolean() || value["value"].is_number_integer()))
      throw std::runtime_error(
        "TypeError: numpy.linalg.svd keyword '" + name +
        "' must be a constant boolean");
    return value["value"].is_boolean() ? value["value"].get<bool>()
                                       : value["value"].get<long long>() != 0;
  }
  return fallback;
}

bool numpy_call_expr::svd_values_only() const
{
  return !svd_flag("compute_uv", true);
}

// A 2x2 matrix: v are the eigenvectors of A^T A, u1 = A v1 / sigma1 and u2
// the unit vector orthogonal to u1.
static std::vector<singular_triple>
singular_triples_2x2(const std::vector<std::vector<double>> &m)
{
  const double a = m[0][0], b = m[0][1], c = m[1][0], d = m[1][1];
  const double largest =
    (std::hypot(a + d, c - b) + std::hypot(a - d, b + c)) / 2;
  const double smallest = std::fabs(a * d - b * c) / largest;
  const double p = a * a + c * c, q = a * b + c * d, r = b * b + d * d;
  const double theta = std::atan2(2 * q, p - r) / 2;
  const std::vector<std::vector<double>> v = {
    {std::cos(theta), std::sin(theta)}, {-std::sin(theta), std::cos(theta)}};
  std::vector<singular_triple> triples;
  for (std::size_t k = 0; k < 2; ++k)
  {
    const double sigma = k == 0 ? largest : smallest;
    const std::vector<double> image = {
      a * v[k][0] + b * v[k][1], c * v[k][0] + d * v[k][1]};
    std::vector<double> u = {image[0] / sigma, image[1] / sigma};
    // A v / sigma amplifies rounding by sigma1 / sigma2: u2 is the unit
    // vector orthogonal to u1, on the side A v2 points to.
    if (k == 1)
    {
      const double side =
        image[1] * triples[0].u[0] - image[0] * triples[0].u[1];
      u = {-triples[0].u[1], triples[0].u[0]};
      if (side < 0)
        u = {-u[0], -u[1]};
    }
    triples.push_back({sigma, u, v[k]});
  }
  return triples;
}

// The smallest gap between consecutive singular values. A gap within
// their rounding may be a repeated value, and rounding can make it negative.
static double
singular_gap(const std::vector<singular_triple> &triples, double rounding)
{
  double gap = INFINITY;
  for (std::size_t k = 0; k + 1 < triples.size(); ++k)
    gap = std::min(gap, triples[k].sigma - triples[k + 1].sigma);
  if (gap <= rounding)
    throw std::runtime_error(
      "TypeError: numpy.linalg.svd of a non-diagonal matrix with a repeated "
      "singular value is not supported");
  return gap;
}

// svd's (U, S, Vh) of a 2x2 or diagonal matrix. Each pair of singular
// vectors has an arbitrary sign, flipped together so U @ diag(S) @ Vh keeps
// A unless the singular value is zero; their components are as accurate as
// the gap between the singular values allows.
// Whether svd's factors of a matrix that is not diagonal take the dense
// route: any but a 2x2 matrix, and a 2x2 one whose singular value is
// repeated, as its vectors may be any rotation of the plane.
static bool dense_factor_route(const std::vector<std::vector<double>> &m)
{
  if (svd_order(m) != 2)
    return true;
  const std::vector<singular_triple> triples = singular_triples_2x2(m);
  return triples[0].sigma - triples[1].sigma <= 2e-12 * frobenius_norm(m);
}

// Whether two entries of a diagonal matrix share a magnitude. eigh, which
// hermitian=True calls, may return the vectors of such a singular value in
// any order: NumPy 2.5.5 swaps the columns of the identity.
static bool repeated_magnitude(const std::vector<std::vector<double>> &m)
{
  const std::vector<singular_triple> triples = diagonal_singular_triples(m);
  return std::adjacent_find(
           triples.begin(),
           triples.end(),
           [](const singular_triple &a, const singular_triple &b) {
             return a.sigma == b.sigma;
           }) != triples.end();
}

// A row of Vh whose singular value `sigma` is within `radius` of `computed`.
// With hermitian=True NumPy before 2.5 scales it by the eigenvalue's sign,
// so that of an exactly zero one is a zero row.
std::vector<exprt> numpy_call_expr::vh_row(
  std::vector<exprt> row,
  const exprt &sigma,
  double computed,
  double radius)
{
  if (computed > radius || !svd_flag("hermitian", false))
    return row;
  const exprt zero = from_double(0.0, double_type());
  const exprt zeroed =
    and_exprt(nondet_bool(), binary_relation_exprt(sigma, "=", zero));
  for (exprt &entry : row)
    entry = if_exprt(zeroed, zero, entry);
  return row;
}

exprt numpy_call_expr::svd_factors(const std::vector<std::vector<double>> &m)
{
  const std::size_t n = svd_order(m);
  const bool diagonal = n != 0 && is_diagonal(m);
  if (
    diagonal ? svd_flag("hermitian", false) && repeated_magnitude(m)
             : dense_factor_route(m))
    return dense_svd_factors(m);
  const std::vector<singular_triple> triples =
    diagonal ? diagonal_singular_triples(m) : singular_triples_2x2(m);
  const double norm = frobenius_norm(m);
  const double value_radius = diagonal ? 0.0 : 1e-12 * norm;
  const double gap =
    diagonal ? INFINITY : singular_gap(triples, 2 * value_radius);
  const double vector_radius = diagonal ? 0.0 : 1e-12 * (1 + norm / gap);
  std::vector<exprt> sigmas;
  std::vector<std::vector<exprt>> us, vs;
  for (const singular_triple &t : triples)
  {
    sigmas.push_back(lapack_value(t.sigma, value_radius));
    // A zero singular value ties no sign between its u and v.
    const exprt flip = nondet_bool();
    const exprt flip_v = t.sigma == 0.0 ? nondet_bool() : flip;
    std::vector<exprt> u, v;
    for (std::size_t i = 0; i < n; ++i)
    {
      const exprt ui = lapack_value(t.u[i], vector_radius);
      const exprt vi = lapack_value(t.v[i], vector_radius);
      u.push_back(if_exprt(flip, negate_double(ui), ui));
      v.push_back(if_exprt(flip_v, negate_double(vi), vi));
    }
    us.push_back(u);
    vs.push_back(v);
  }
  assume_singular_order(sigmas);
  std::vector<exprt> u_rows, vh_rows;
  for (std::size_t i = 0; i < n; ++i)
  {
    std::vector<exprt> row;
    for (std::size_t k = 0; k < n; ++k)
      row.push_back(us[k][i]);
    u_rows.push_back(double_array(row));
    vh_rows.push_back(
      double_array(vh_row(vs[i], sigmas[i], triples[i].sigma, value_radius)));
  }
  return linalg_tuple(
    {double_array(u_rows), double_array(sigmas), double_array(vh_rows)});
}

// Assumes |sum - target| <= bound. A program subtracts each entry of A from
// its reconstruction, and 1 from the norm of a singular vector, but compares
// two vectors' product with 0 directly (a NaN target).
void numpy_call_expr::relate_near(const exprt &sum, double target, double bound)
{
  const exprt measured =
    std::isnan(target)
      ? sum
      : ieee_op("ieee_sub", sum, from_double(target, double_type()));
  code_assumet within{binary_relation_exprt(
    abs_double(measured), "<=", from_double(bound, double_type()))};
  within.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(within);
}

// The orthonormality relations of the `boxed` columns of U (`columns`) or
// rows of Vh, each within `radius` of `vectors`.
void numpy_call_expr::relate_orthogonality(
  const exprt &factor,
  bool columns,
  const dense_spectrum::matrix &vectors,
  const std::vector<bool> &boxed,
  double radius)
{
  const std::size_t length = vectors.front().size();
  for (std::size_t a = 0; a < vectors.size(); ++a)
    for (std::size_t b = a; boxed[a] && b < vectors.size(); ++b)
    {
      if (!boxed[b])
        continue;
      std::vector<std::vector<box_factor>> terms;
      for (std::size_t i = 0; i < length; ++i)
        terms.push_back({{vectors[a][i], radius}, {vectors[b][i], radius}});
      relate_near(
        factor_product(factor, a, b, length, columns),
        a == b ? 1.0 : NAN,
        implied_bound(terms, a == b ? 1.0 : 0.0));
    }
}

// The reconstruction and orthogonality relations of svd's factors as a
// program spells them over the stored results: each entry of
// U[:, :k] diag(S) Vh[:k, :] within its bound of A's, and the columns of U
// and the rows of Vh orthonormal within theirs. They hold at every point of
// the factors' boxes (a singular value past the rank, whose vectors take
// independent signs, counts as either sign), so they restrict nothing; they
// let a solver relate the results to the matrix without exploring the
// boxes. A vector no box bounds (`boxed` false: a rotation in a plane) has
// none.
void numpy_call_expr::bind_svd_relations(
  const std::vector<std::vector<double>> &m,
  const dense_spectrum::singular_system &system,
  const std::array<exprt, 3> &factors,
  const std::pair<double, double> &radii,
  const std::array<std::vector<bool>, 2> &boxed)
{
  const double value_radius = radii.first, r = radii.second;
  const std::size_t k = system.sigma.size(), rank = system.rank;
  // Each reconstructed entry is a sum of k products of three results; past
  // max_reconstruction_products of them, or with a term over a vector no
  // box bounds, a solver takes minutes to find a counterexample, so the
  // matrix keeps only the orthogonality ones.
  bool reconstruct = m.size() * m[0].size() * k <= max_reconstruction_products;
  for (std::size_t l = 0; l < k; ++l)
    reconstruct = reconstruct && boxed[0][l] && boxed[1][l];
  for (std::size_t i = 0; reconstruct && i < m.size(); ++i)
    for (std::size_t j = 0; j < m[i].size(); ++j)
    {
      std::vector<std::vector<box_factor>> terms;
      for (std::size_t l = 0; l < k; ++l)
        terms.push_back(
          {{system.u[l][i], r},
           l < rank ? box_factor{system.sigma[l], value_radius}
                    : box_factor{0.0, system.sigma[l] + value_radius},
           {system.v[l][j], r}});
      relate_near(
        reconstructed_entry(factors, i, j, k),
        m[i][j],
        implied_bound(terms, m[i][j]));
    }
  relate_orthogonality(factors[0], true, system.u, boxed[0], r);
  relate_orthogonality(factors[2], false, system.v, boxed[1], r);
  if (system.u_rest.size() >= 2)
    relate_free_vectors(m, factors[0], true, system.u.size(), rank);
  if (system.v_rest.size() >= 2)
    relate_free_vectors(m, factors[2], false, system.v.size(), rank);
}

// A v for each row of Vh past the rank (A^T u for each column of U,
// `columns`), as a program spells it: within rounding of zero, as LAPACK's
// A is within lapack_tolerance ||A|| of U diag(S) Vh, its vectors are
// orthonormal within 2 lapack_tolerance and its singular values past the
// rank within 4e-12 ||A||. The orthonormality of these vectors, a product
// of two unknowns, is left to space_vectors' construction in a plane, and
// out in more dimensions: as a relation it makes a solver take minutes to
// find a counterexample.
void numpy_call_expr::relate_free_vectors(
  const std::vector<std::vector<double>> &m,
  const exprt &factor,
  bool columns,
  std::size_t count,
  std::size_t rank)
{
  const std::size_t length = columns ? m.size() : m[0].size();
  const std::size_t others = columns ? m[0].size() : m.size();
  const double norm = frobenius_norm(m);
  const double k = static_cast<double>(std::min(length, others));
  const double image =
    1e-12 * norm * (2 + 2 * static_cast<double>(rank) + 4 * k) +
    1e-14 * (1 + norm);
  for (std::size_t a = rank; a < count; ++a)
    for (std::size_t o = 0; o < others; ++o)
    {
      std::vector<exprt> terms;
      for (std::size_t i = 0; i < length; ++i)
        terms.push_back(ieee_op(
          "ieee_mul",
          from_double(columns ? m[i][o] : m[o][i], double_type()),
          columns ? element(element(factor, i), a)
                  : element(element(factor, a), i)));
      relate_near(summed(terms), NAN, image);
    }
}

// A v - s u for the columns of U and rows of Vh at `columns`, as a program
// spells it: within the bound relate_free_vectors derives for s = 0, which
// covers a positive s, as U diag(S) Vh is within lapack_tolerance ||A|| of
// A and the vectors are orthonormal within 2 lapack_tolerance.
void numpy_call_expr::relate_singular_vectors(
  const std::vector<std::vector<double>> &m,
  const std::array<exprt, 3> &factors,
  const std::vector<std::size_t> &columns)
{
  const double norm = frobenius_norm(m);
  const double k = static_cast<double>(std::min(m.size(), m[0].size()));
  const double bound = 1e-12 * norm * (2 + 6 * k) + 1e-14 * (1 + norm);
  for (std::size_t c : columns)
    for (std::size_t i = 0; i < m.size(); ++i)
    {
      std::vector<exprt> terms;
      for (std::size_t j = 0; j < m[i].size(); ++j)
        terms.push_back(ieee_op(
          "ieee_mul",
          from_double(m[i][j], double_type()),
          element(element(factors[2], c), j)));
      relate_near(
        ieee_op(
          "ieee_sub",
          summed(terms),
          ieee_op(
            "ieee_mul",
            element(factors[1], c),
            element(element(factors[0], i), c))),
        NAN,
        bound);
    }
}

// The coefficients and components of unit vectors lie within [-1, 1].
constexpr double unit_box = 1 + 1e-9;

// The coefficients of a space's vectors over a basis of it. For a plane, a
// rotation or reflection: the unit (a, b), within 1e-10 of it, the first
// vector a b1 + b b2 and the second +-(-b b1 + a b2). For more dimensions,
// each coefficient of the first `count` vectors anywhere in [-1, 1]:
// products of unknowns that kept the vectors orthonormal would take a
// solver minutes.
space_turn numpy_call_expr::turn(std::size_t dimension, std::size_t count)
{
  space_turn turn;
  if (dimension == 2)
  {
    const exprt a = lapack_value(0.0, unit_box),
                b = lapack_value(0.0, unit_box);
    relate_near(
      ieee_op("ieee_add", ieee_op("ieee_mul", a, a), ieee_op("ieee_mul", b, b)),
      1.0,
      1e-10);
    turn.q = {{a, negate_double(b)}, {b, a}};
  }
  else
  {
    for (std::size_t j = 0; j < dimension; ++j)
    {
      turn.q.emplace_back();
      for (std::size_t c = 0; c < count; ++c)
        turn.q.back().push_back(lapack_value(0.0, unit_box));
    }
    // Free coefficients already take either sign.
    turn.flip = false_exprt();
    return turn;
  }
  turn.flip = nondet_bool();
  return turn;
}

// The first `count` vectors of an orthonormal set LAPACK may return anywhere
// in the space the orthonormal `basis` spans: vector c is the sum of
// q[j][c] basis[j] for the turn's coefficients, the last of a plane flipped by
// the turn, up to the components' slack, which covers how far LAPACK's space
// lies from the computed one (`tilt` per component), LAPACK's own
// orthogonality and rounding.
std::vector<std::vector<exprt>> numpy_call_expr::space_vectors(
  const dense_spectrum::matrix &basis,
  std::size_t count,
  double tilt,
  const space_turn &turn)
{
  const std::size_t d = basis.size(), length = basis.front().size();
  const double slack = 4 * tilt + 16 * lapack_tolerance +
                       static_cast<double>((d - 1) * (d - 1)) * 1e-15;
  std::vector<std::vector<exprt>> vectors;
  for (std::size_t c = 0; c < count; ++c)
  {
    std::vector<exprt> vector;
    for (std::size_t i = 0; i < length; ++i)
    {
      exprt centre = ieee_op(
        "ieee_mul", turn.q[0][c], from_double(basis[0][i], double_type()));
      for (std::size_t j = 1; j < d; ++j)
        centre = ieee_op(
          "ieee_add",
          centre,
          ieee_op(
            "ieee_mul", turn.q[j][c], from_double(basis[j][i], double_type())));
      const exprt x = lapack_value(0.0, unit_box);
      relate_near(
        ieee_op(
          "ieee_sub",
          x,
          c + 1 == d && d == 2
            ? if_exprt(turn.flip, negate_double(centre), centre)
            : centre),
        NAN,
        slack);
      vector.push_back(x);
    }
    vectors.push_back(vector);
  }
  return vectors;
}

// The vectors of a factor past the rank: a single one, which completes the
// space the others leave, fixed up to its sign; any orthonormal set of that
// space when it has more dimensions, as space_vectors gives them.
std::vector<std::vector<exprt>> numpy_call_expr::vectors_past_rank(
  const dense_spectrum::matrix &vectors,
  const dense_spectrum::matrix &rest,
  std::size_t rank,
  double radius)
{
  const std::size_t count = vectors.size() - rank;
  // The plane is as far from LAPACK's as the first `rank` vectors are from
  // their computed ones, to which it is orthogonal.
  const double tilt =
    1.01 * std::sqrt(static_cast<double>(rank)) *
    (std::sqrt(static_cast<double>(vectors.front().size())) * radius +
     2 * lapack_tolerance);
  if (rest.size() >= 2 && count > 0)
    return space_vectors(rest, count, tilt, turn(rest.size(), count));
  std::vector<std::vector<exprt>> out;
  for (std::size_t j = rank; j < vectors.size(); ++j)
  {
    std::vector<exprt> components;
    for (double component : vectors[j])
      components.push_back(lapack_value(component, radius));
    out.push_back(with_any_sign(components));
  }
  return out;
}

// Whether the singular values above rounding at j and j + 1 are within
// rounding of each other: a repeated value, whose vectors LAPACK may rotate
// in the space they span.
static std::vector<bool> repeated_pairs(
  const dense_spectrum::singular_system &system,
  double value_radius)
{
  std::vector<bool> starts(system.rank, false);
  for (std::size_t j = 0; j + 1 < system.rank; ++j)
    starts[j] = system.sigma[j] - system.sigma[j + 1] <= 2 * value_radius;
  return starts;
}

// How far LAPACK's singular vectors (or the plane of a repeated value's) of
// the values above rounding may lie from the computed ones: as the gaps
// between those values, other than within a repeated pair, and between the
// smallest of them and the rest (zero singular values, or the vectors that
// complete a full factor), allow.
static double determined_vector_radius(
  const dense_spectrum::singular_system &system,
  const std::vector<bool> &pairs,
  double norm)
{
  const std::size_t rank = system.rank;
  double gap = INFINITY;
  for (std::size_t j = 0; j + 1 < rank; ++j)
    if (!pairs[j])
      gap = std::min(gap, system.sigma[j] - system.sigma[j + 1]);
  const bool completed = rank < system.u.size() || rank < system.v.size();
  if (rank > 0 && completed)
    gap = std::min(
      gap,
      system.sigma[rank - 1] -
        (rank < system.sigma.size() ? system.sigma[rank] : 0.0));
  return 1e-12 * (1 + norm / gap);
}

// The singular vectors of the values above rounding: each pair within
// `radius` of the computed one, with a sign LAPACK picks per triple, and
// those of a repeated value an orthonormal set anywhere in the space their
// computed ones span, turned the same way in U and in Vh (so U diag(S) Vh is
// kept). `free_columns` lists those whose turn has free coefficients.
void numpy_call_expr::determined_vectors(
  const dense_spectrum::singular_system &system,
  const std::vector<bool> &pairs,
  double radius,
  std::vector<std::vector<exprt>> &us,
  std::vector<std::vector<exprt>> &vs,
  std::array<std::vector<bool>, 2> &boxed,
  std::vector<std::size_t> &free_columns)
{
  const auto box = [&](const std::vector<double> &vector) {
    std::vector<exprt> components;
    for (double component : vector)
      components.push_back(lapack_value(component, radius));
    return components;
  };
  const double length =
    static_cast<double>(system.u.front().size() + system.v.front().size());
  for (std::size_t j = 0; j < system.rank;)
  {
    if (!pairs[j])
    {
      const exprt flip = nondet_bool();
      us.push_back(signed_by(flip, box(system.u[j])));
      vs.push_back(signed_by(flip, box(system.v[j])));
      boxed[0].push_back(true);
      boxed[1].push_back(true);
      ++j;
      continue;
    }
    std::size_t d = 2;
    while (pairs[j + d - 1])
      ++d;
    // The computed space of a repeated value is as far from LAPACK's as
    // each of its vectors may be.
    const double tilt = 1.01 * std::sqrt(static_cast<double>(d)) *
                        (std::sqrt(length) * radius + 2 * lapack_tolerance);
    const space_turn shared = turn(d, d);
    if (d > 2)
      for (std::size_t c = j; c < j + d; ++c)
        free_columns.push_back(c);
    const auto run = [&](const dense_spectrum::matrix &vectors) {
      return dense_spectrum::matrix(
        vectors.begin() + j, vectors.begin() + j + d);
    };
    for (auto &u : space_vectors(run(system.u), d, tilt, shared))
      us.push_back(u);
    for (auto &v : space_vectors(run(system.v), d, tilt, shared))
      vs.push_back(v);
    boxed[0].insert(boxed[0].end(), d, false);
    boxed[1].insert(boxed[1].end(), d, false);
    j += d;
  }
}

// svd's (U, S, Vh) of a dense matrix (square and larger than 2x2, or
// rectangular) whose singular values above rounding are distinct: each
// singular triple of those within the radius the gaps allow of the
// extended-precision one, which singular_system_of checked against the
// reconstruction and orthogonality relations, with a sign LAPACK picks per
// triple. The vectors past the rank (zero singular values, and the extra
// ones of a full factor) span what the others leave: a single one is fixed
// up to its sign, and two or more are any orthonormal basis of that space.
// U is m x m and Vh n x n with full_matrices, and m x k and k x n without
// (k = min(m, n)).
exprt numpy_call_expr::dense_svd_factors(
  const std::vector<std::vector<double>> &m)
{
  const dense_spectrum::singular_system system =
    dense_spectrum::singular_system_of(m, svd_flag("full_matrices", true));
  const std::size_t k = system.sigma.size(), rank = system.rank;
  const double norm = frobenius_norm(m);
  const double value_radius = 1e-12 * norm;
  const std::vector<bool> pairs = repeated_pairs(system, value_radius);
  const double vector_radius = determined_vector_radius(system, pairs, norm);
  if (vector_radius > 1e-6)
    throw std::runtime_error(
      "TypeError: numpy.linalg.svd of a matrix larger than 2x2 with close "
      "singular values is not supported");
  std::vector<std::vector<exprt>> us, vs;
  std::array<std::vector<bool>, 2> boxed;
  std::vector<std::size_t> free_columns;
  determined_vectors(system, pairs, vector_radius, us, vs, boxed, free_columns);
  for (auto &u :
       vectors_past_rank(system.u, system.u_rest, rank, vector_radius))
    us.push_back(u);
  for (auto &v :
       vectors_past_rank(system.v, system.v_rest, rank, vector_radius))
    vs.push_back(v);
  boxed[0].resize(us.size(), system.u_rest.size() < 2);
  boxed[1].resize(vs.size(), system.v_rest.size() < 2);
  std::vector<exprt> sigmas;
  for (std::size_t j = 0; j < k; ++j)
    sigmas.push_back(lapack_value(system.sigma[j], value_radius));
  assume_singular_order(sigmas);
  std::vector<exprt> u_rows, vh_rows;
  for (std::size_t i = 0; i < m.size(); ++i)
  {
    std::vector<exprt> row;
    for (const auto &u : us)
      row.push_back(u[i]);
    u_rows.push_back(double_array(row));
  }
  for (const auto &v : vs)
    vh_rows.push_back(double_array(v));
  const exprt u = stored(double_array(u_rows));
  const exprt s = stored(double_array(sigmas));
  const exprt vh = stored(double_array(vh_rows));
  bind_svd_relations(
    m, system, {u, s, vh}, {value_radius, vector_radius}, boxed);
  relate_singular_vectors(m, {u, s, vh}, free_columns);
  if (!svd_flag("hermitian", false))
    return linalg_tuple({u, s, vh});
  for (std::size_t j = 0; j < k; ++j)
    vh_rows[j] =
      double_array(vh_row(vs[j], element(s, j), system.sigma[j], value_radius));
  return linalg_tuple({u, s, double_array(vh_rows)});
}

// NumPy evaluates these with its own vectorised code where the CPU has it
// (SVML on AVX-512 is tested to 4 ulps of the exact value, tanh differs from
// glibc by 2 ulps even without it), so the bound is wider than libm's.
exprt numpy_call_expr::numpy_math_value(const std::string &function, double x)
{
  return bounded_math(converter_, call_).literal(function, x);
}

// A tuple literal, read as the list NumPy makes of it.
static nlohmann::json tuples_as_lists(nlohmann::json node)
{
  if (node.value("_type", "") == "Tuple")
    node["_type"] = "List";
  if (node.contains("elts"))
    for (nlohmann::json &element : node["elts"])
      element = tuples_as_lists(element);
  return node;
}

// The ufuncs whose only route is the bounded model: anything outside it is
// refused rather than handed to a path that does not know them.
std::optional<exprt>
numpy_call_expr::try_bounded_ufunc(const std::string &function)
{
  static const std::set<std::string> ufuncs = {
    "expm1",
    "log1p",
    "exp2",
    "arcsinh",
    "arccosh",
    "arctanh",
    "cbrt",
    "hypot",
    "arctan2"};
  if (!ufuncs.count(function))
    return std::nullopt;
  const std::size_t arity = bounded_math::is_bounded_binary(function) ? 2 : 1;
  reject_ufunc_keywords_and_arity(call_, function, arity);
  if (arity == 2)
    return bounded_binary_ufunc(function);
  const nlohmann::json arg = tuples_as_lists(call_["args"][0]);
  numeric_value constant;
  std::vector<std::vector<numeric_value>> rows;
  std::vector<numeric_value> row;
  const bool plain = !masks_or_writes(call_, arity);
  if (plain && try_extract_numeric_constant(arg, constant))
    return numpy_math_value(function, to_double(constant));
  if (
    plain && (try_extract_numeric_1d_list(arg, row) ||
              try_extract_numeric_2d_list(arg, rows)))
    return retype_lhs(numpy_math_list(function, arg));
  if (std::optional<exprt> result = elementwise_math(function, arg))
    return result;
  throw std::runtime_error(
    "TypeError: numpy." + function + " of this argument is not supported");
}

// hypot, arctan2, power or float_power of numbers, arrays or views in
// float64, broadcast as NumPy does.
exprt numpy_call_expr::bounded_binary_ufunc(const std::string &function)
{
  std::vector<exprt> operands;
  for (const nlohmann::json &arg : {call_["args"][0], call_["args"][1]})
  {
    numeric_value number;
    std::optional<exprt> literal = literal_array_operand(arg);
    if (!literal && try_extract_numeric_constant(arg, number))
      literal = from_double(to_double(number), double_type());
    operands.push_back(literal ? *literal : elementwise_operand(function, arg));
  }
  const exprt &a = operands[0], &b = operands[1];
  for (const exprt &operand : operands)
    if (!type_utils::is_number_type(array_leaf_type(operand.type())))
      throw std::runtime_error(
        "TypeError: numpy." + function + " of a non-number is not supported");
  const std::string model =
    function == "power" || function == "float_power" ? "pow" : function;
  return apply_ufunc(
    function, {a, b}, double_type(), [&](const std::vector<exprt> &x) {
      return bounded_math(converter_, call_)
        .binary(model, x[0], x[1], math_module::numpy);
    });
}

// The arithmetic ufuncs and aliases the element-wise lowering computes: under
// where=/out= for all of them, and always for those that have no other route
// (true_divide is divide, square is multiply(x, x), and the unary negative,
// positive and absolute keep their operand's dtype).
static std::optional<std::size_t> arithmetic_arity(const std::string &name)
{
  static const std::map<std::string, std::size_t> arity = {
    {"add", 2},
    {"subtract", 2},
    {"multiply", 2},
    {"divide", 2},
    {"true_divide", 2},
    {"power", 2},
    {"pow", 2},
    {"floor_divide", 2},
    {"remainder", 2},
    {"mod", 2},
    {"fmod", 2},
    {"float_power", 2},
    {"square", 1},
    {"negative", 1},
    {"positive", 1},
    {"absolute", 1},
    {"fabs", 1},
    {"reciprocal", 1}};
  auto it = arity.find(name);
  if (it == arity.end())
    return std::nullopt;
  return it->second;
}

// The dtype NumPy computes an arithmetic ufunc in: float64 for division,
// fabs or any float operand, int64 for integers. Booleans and other types
// reject.
static typet
arithmetic_leaf(const std::string &function, const std::vector<exprt> &operands)
{
  bool floating =
    function == "divide" || function == "true_divide" || function == "fabs";
  for (const exprt &operand : operands)
  {
    const type2tc leaf = scalar_probe_type(array_leaf_type(operand.type()));
    if (is_bool_type(leaf) || !type_utils::is_number_type(leaf))
      throw std::runtime_error(
        "TypeError: numpy." + function + "() of " +
        (is_bool_type(leaf) ? "a bool operand" : "this operand") +
        " is not supported");
    floating = floating || is_floatbv_type(leaf);
  }
  return floating ? double_type() : signedbv_typet(64);
}

// The constant element an index of a literal array reads.
static exprt constant_element(const exprt &element)
{
  if (element.id() == "typecast")
    return constant_element(element.op0());
  if (
    element.id() != "index" || !element.op1().is_constant() ||
    element.op0().id() != "array")
    return element;
  BigInt position;
  if (to_integer(element.op1(), position))
    return element;
  const exprt::operandst &items = element.op0().operands();
  const std::size_t i = position.to_uint64();
  return i < items.size() ? constant_element(items[i]) : element;
}

// base ** exponent in int64 as NumPy computes it, by squaring, wrapping on
// overflow; a constant exponent takes only the bits it has. A negative
// exponent is NumPy's ValueError, which the caller raises. Each step is bound
// to a temporary, as nesting the squares would double the formula each time.
exprt numpy_call_expr::integer_power(const exprt &base, const exprt &exponent)
{
  const typet &type = base.type();
  std::size_t bits = 64;
  BigInt known;
  const exprt literal = constant_element(exponent);
  if (literal.is_constant() && !to_integer(literal, known))
  {
    if (known < 0)
      return from_integer(0, type);
    bits = 0;
    for (BigInt rest = known; rest > 0; rest /= 2)
      ++bits;
  }
  exprt result = from_integer(1, type), square = base;
  for (std::size_t k = 0; k < bits; ++k)
  {
    exprt shifted("lshr", type);
    shifted.copy_to_operands(exponent, from_integer(k, type));
    exprt bit("bitand", type);
    bit.copy_to_operands(shifted, from_integer(1, type));
    exprt product("*", type);
    product.copy_to_operands(result, square);
    result = bind_once(if_exprt(
      not_exprt(equality_exprt(bit, from_integer(0, type))), product, result));
    exprt next("*", type);
    next.copy_to_operands(square, square);
    square = bind_once(next);
  }
  return result;
}

// negative, positive, absolute, fabs or reciprocal of one element of
// `leaf`; absolute of the smallest integer wraps to itself, as NumPy's does.
std::optional<exprt>
numpy_call_expr::unary_element(const std::string &function, const exprt &x)
{
  if (function == "positive")
    return x;
  exprt negated("unary-", x.type());
  negated.copy_to_operands(x);
  if (function == "negative")
    return negated;
  if (function == "reciprocal")
    return reciprocal_element(x);
  if (function != "absolute" && function != "fabs")
    return std::nullopt;
  if (is_floatbv_type(python_expr::scalar_probe_type(x.type())))
    return abs_double(x);
  return exprt(if_exprt(
    binary_relation_exprt(x, "<", from_integer(0, x.type())), negated, x));
}

// 1 / x in x's dtype: IEEE division for a float, and for an integer the
// quotient truncated, as NumPy's loop converts 1.0 / x; that conversion of
// 1.0 / 0 is up to the platform, so a zero gives any value.
exprt numpy_call_expr::reciprocal_element(const exprt &x)
{
  const typet &type = x.type();
  if (is_floatbv_type(scalar_probe_type(type)))
  {
    exprt quotient("ieee_div", type);
    quotient.copy_to_operands(from_double(1.0, type), x);
    quotient.add("rounding_mode") =
      symbol_exprt("c:@__ESBMC_rounding_mode", int_type());
    return quotient;
  }
  const auto is = [&](int value) {
    return equality_exprt(x, from_integer(value, type));
  };
  return if_exprt(
    is(1),
    from_integer(1, type),
    if_exprt(
      is(-1),
      from_integer(-1, type),
      if_exprt(is(0), nondet_value(type, "$ufunc$"), from_integer(0, type))));
}

// power of one element pair: by squaring in int64, or the bounded pow.
std::optional<exprt> numpy_call_expr::power_element(
  const std::string &function,
  const typet &leaf,
  const exprt &a,
  const exprt &b)
{
  if (function != "power" && function != "pow")
    return std::nullopt;
  if (!is_floatbv_type(scalar_probe_type(leaf)))
    return integer_power(a, b);
  return bounded_math(converter_, call_)
    .binary("pow", a, b, math_module::numpy);
}

// floor_divide, remainder/mod or fmod of one element pair: NumPy's // and %
// as the array operators compute them, or C's fmod, whose remainder keeps
// the dividend's sign. An integer zero divisor gives 0, and -1 divides any
// integer, the smallest included.
std::optional<exprt> numpy_call_expr::division_element(
  const std::string &function,
  const typet &leaf,
  const exprt &a,
  const exprt &b)
{
  static const std::map<std::string, std::string> python_ops = {
    {"floor_divide", "FloorDiv"}, {"remainder", "Mod"}, {"mod", "Mod"}};
  if (const auto op = python_ops.find(function); op != python_ops.end())
    return converter_.numpy_element_op(op->second, a, b, leaf);
  if (function != "fmod")
    return std::nullopt;
  if (is_floatbv_type(scalar_probe_type(leaf)))
    return converter_.get_math_handler().handle_fmod(a, b, nlohmann::json());
  exprt truncated("mod", leaf);
  truncated.copy_to_operands(a, b);
  return if_exprt(
    or_exprt(
      equality_exprt(b, from_integer(0, leaf)),
      equality_exprt(b, from_integer(-1, leaf))),
    from_integer(0, leaf),
    truncated);
}

// One element of an arithmetic ufunc, its operands already of `leaf`.
exprt numpy_call_expr::arithmetic_element(
  const std::string &function,
  const typet &leaf,
  const std::vector<exprt> &x)
{
  static const std::map<std::string, std::pair<irep_idt, irep_idt>> ops = {
    {"add", {"ieee_add", "+"}},
    {"subtract", {"ieee_sub", "-"}},
    {"multiply", {"ieee_mul", "*"}},
    {"square", {"ieee_mul", "*"}},
    {"divide", {"ieee_div", "/"}},
    {"true_divide", {"ieee_div", "/"}}};
  const exprt &a = x.front(), &b = x.back();
  if (std::optional<exprt> unary = unary_element(function, a))
    return *unary;
  if (std::optional<exprt> quotient = division_element(function, leaf, a, b))
    return *quotient;
  if (std::optional<exprt> power = power_element(function, leaf, a, b))
    return *power;
  const auto &[ieee_op_id, integer_op] = ops.at(function);
  const bool floating = is_floatbv_type(scalar_probe_type(leaf));
  exprt result(floating ? ieee_op_id : integer_op, leaf);
  result.copy_to_operands(a, b);
  if (floating)
    result.add("rounding_mode") =
      symbol_exprt("c:@__ESBMC_rounding_mode", int_type());
  return result;
}

// add, subtract, multiply, divide and power under where=/out=, and the
// true_divide and square aliases, through the element-wise lowering of the
// math ufuncs: inputs, mask and out= evaluated once, masked elements left
// to out=, and NumPy's checks raised before anything is written.
std::optional<exprt>
numpy_call_expr::try_arithmetic_ufunc(const std::string &function)
{
  static const std::set<std::string> own_route = {
    "true_divide",
    "square",
    "negative",
    "positive",
    "absolute",
    "floor_divide",
    "remainder",
    "mod",
    "fmod",
    "float_power",
    "reciprocal",
    "fabs"};
  const std::optional<std::size_t> arity = arithmetic_arity(function);
  if (!arity || (!own_route.count(function) && !masks_or_writes(call_, *arity)))
    return std::nullopt;
  reject_ufunc_keywords_and_arity(call_, function, *arity);
  // float_power is power computed in float64, as the bounded route does.
  if (function == "float_power")
    return bounded_binary_ufunc(function);
  std::vector<exprt> inputs;
  // Converted as the program wrote them: an integer literal keeps its dtype.
  for (std::size_t i = 0; i < *arity; ++i)
    inputs.push_back(elementwise_operand(function, call_["args"][i]));
  const typet leaf = arithmetic_leaf(function, inputs);
  const auto as_leaf = [&](const std::vector<exprt> &e) {
    std::vector<exprt> x;
    for (const exprt &element : e)
      x.push_back(
        element.type() == leaf ? element : typecast_exprt(element, leaf));
    return x;
  };
  const bool integer_power = !is_floatbv_type(scalar_probe_type(leaf)) &&
                             (function == "power" || function == "pow");
  const ufunc_check negative_exponent{
    "ValueError",
    "Integers to negative integer powers are not allowed.",
    [&](const std::vector<exprt> &e) {
      return binary_relation_exprt(
        as_leaf(e).back(), "<", from_integer(0, leaf));
    }};
  return apply_ufunc(
    function,
    inputs,
    leaf,
    [&](const std::vector<exprt> &e) {
      return arithmetic_element(function, leaf, as_leaf(e));
    },
    integer_power ? &negative_exponent : nullptr);
}

static bool is_numeric_literal_operand(const nlohmann::json &arg)
{
  numeric_value constant;
  std::vector<numeric_value> row;
  std::vector<std::vector<numeric_value>> rows;
  const nlohmann::json node = tuples_as_lists(arg);
  return try_extract_numeric_constant(node, constant) ||
         try_extract_numeric_1d_list(node, row) ||
         try_extract_numeric_2d_list(node, rows);
}

// numpy.power with an operand known only at run time and a float element:
// the bounded pow of each pair of elements. Literal and integer operands
// keep their exact routes.
std::optional<exprt>
numpy_call_expr::try_runtime_power(const std::string &function)
{
  if (
    (function != "power" && function != "pow") || call_["args"].size() != 2 ||
    masks_or_writes(call_, 2))
    return std::nullopt;
  const nlohmann::json &args = call_["args"];
  if (
    is_numeric_literal_operand(args[0]) && is_numeric_literal_operand(args[1]))
    return std::nullopt;
  if (!may_hold_float(args[0]) && !may_hold_float(args[1]))
    return std::nullopt;
  return bounded_binary_ufunc("power");
}

// Whether an operand's elements may be floats, read without converting an
// operand whose conversion has effects (a call, or any other expression).
bool numpy_call_expr::may_hold_float(const nlohmann::json &arg)
{
  if (std::optional<exprt> literal = literal_array_operand(arg))
    return is_floatbv_type(scalar_probe_type(array_leaf_type(literal->type())));
  if (arg.value("_type", "") != "Name")
    return true;
  return is_floatbv_type(
    scalar_probe_type(array_leaf_type(converter_.get_expr(arg).type())));
}

namespace
{
// An error NumPy raises when it checks a ufunc's operands, before it
// computes or writes anything: raised where the call runs, unlike a
// diagnostic for a form the model does not support.
struct numpy_ufunc_error : std::runtime_error
{
  numpy_ufunc_error(const std::string &type, const std::string &message)
    : std::runtime_error(type + ": " + message), type(type), message(message)
  {
  }
  std::string type, message;
};
} // namespace

static std::optional<nlohmann::json>
out_node(const nlohmann::json &call, std::size_t arity);

// The array a ufunc call whose where=/out= are lowered writes, when it is a
// name or a subscript without calls, which read the same storage again.
static std::optional<nlohmann::json>
named_ufunc_output(const nlohmann::json &ast, const nlohmann::json &call)
{
  static const std::set<std::string> binary = {"hypot", "arctan2", "atan2"};
  static const std::set<std::string> aliases = {
    "asin", "acos", "atan", "asinh", "acosh", "atanh", "atan2"};
  const nlohmann::json &func = call.value("func", nlohmann::json::object());
  const nlohmann::json &module = func.value("value", nlohmann::json::object());
  const std::string name = func.value("attr", "");
  if (
    call.value("_type", "") != "Call" || module.value("_type", "") != "Name" ||
    !is_imported_numpy_module_alias(ast, module.value("id", "")) ||
    !(bounded_math::has_runtime_model(name) ||
      bounded_math::is_float_predicate(name) || aliases.count(name) ||
      arithmetic_arity(name)))
    return std::nullopt;
  const std::size_t arity =
    arithmetic_arity(name).value_or(binary.count(name) ? 2 : 1);
  std::optional<nlohmann::json> out;
  try
  {
    out = out_node(call, arity);
  }
  catch (const std::runtime_error &)
  {
    return std::nullopt;
  }
  const std::string type = out ? out->value("_type", "") : "";
  if (
    (type != "Name" && type != "Subscript") ||
    json_utils::ast_contains_call(*out))
    return std::nullopt;
  return out;
}

// The value an assignment stores in something other than a name.
static void stored_value(
  const nlohmann::json &node,
  std::vector<const nlohmann::json *> &values)
{
  const bool annotated = node.value("_type", "") == "AnnAssign";
  const nlohmann::json &target =
    annotated ? node["target"] : node["targets"][0];
  if (target.value("_type", "") != "Name")
    values.push_back(&node["value"]);
}

// The arguments of a call to a function that is not a numpy one.
static void passed_values(
  const nlohmann::json &ast,
  const nlohmann::json &call,
  std::vector<const nlohmann::json *> &values)
{
  const nlohmann::json &module =
    call["func"].value("value", nlohmann::json::object());
  if (
    module.value("_type", "") == "Name" &&
    is_imported_numpy_module_alias(ast, module.value("id", "")))
    return;
  for (const nlohmann::json &arg : call["args"])
    values.push_back(&arg);
  for (const nlohmann::json &keyword : call["keywords"])
    values.push_back(&keyword["value"]);
}

// The values a node lets escape: returned, stored or passed to a function
// that is not a numpy one.
static std::vector<const nlohmann::json *>
escaping_values(const nlohmann::json &ast, const nlohmann::json &node)
{
  static const std::map<std::string, std::string> fields = {
    {"Return", "value"},
    {"Yield", "value"},
    {"NamedExpr", "value"},
    {"Lambda", "body"},
    {"List", "elts"},
    {"Tuple", "elts"},
    {"Set", "elts"},
    {"Dict", "values"}};
  std::vector<const nlohmann::json *> values;
  const std::string type = node.value("_type", "");
  const auto field = fields.find(type);
  if (field != fields.end())
  {
    const nlohmann::json &value = node[field->second];
    if (value.is_array())
      for (const nlohmann::json &item : value)
        values.push_back(&item);
    else
      values.push_back(&value);
  }
  else if (type == "Assign" || type == "AnnAssign")
    stored_value(node, values);
  else if (type == "Call")
    passed_values(ast, node, values);
  return values;
}

// Such a value would be a copy where NumPy returns the out= array itself.
static void reject_escaping_ufunc_output(
  const nlohmann::json &ast,
  const nlohmann::json &node)
{
  for (const nlohmann::json *value : escaping_values(ast, node))
    if (value->is_object() && named_ufunc_output(ast, *value))
      throw std::runtime_error(
        "TypeError: numpy." + (*value)["func"].value("attr", "") +
        "() with out= is only supported as a statement or assigned to a "
        "name");
}

static void
alias_ufunc_outputs_in(const nlohmann::json &ast, nlohmann::json &node)
{
  if (node.is_object())
  {
    reject_escaping_ufunc_output(ast, node);
    for (auto &child : node.items())
      alias_ufunc_outputs_in(ast, child.value());
    return;
  }
  if (!node.is_array())
    return;
  nlohmann::json body = nlohmann::json::array();
  for (nlohmann::json &statement : node)
  {
    alias_ufunc_outputs_in(ast, statement);
    const std::string type =
      statement.is_object() ? statement.value("_type", "") : "";
    const bool named =
      type == "AnnAssign" ? statement["target"].value("_type", "") == "Name"
      : type == "Assign"  ? std::all_of(
                              statement["targets"].begin(),
                              statement["targets"].end(),
                              [](const nlohmann::json &t) {
                               return t.value("_type", "") == "Name";
                              })
                          : false;
    const std::optional<nlohmann::json> out =
      named && statement["value"].is_object()
        ? named_ufunc_output(ast, statement["value"])
        : std::nullopt;
    if (!out)
    {
      body.push_back(statement);
      continue;
    }
    nlohmann::json call = statement;
    call["_type"] = "Expr";
    call.erase("targets");
    call.erase("target");
    call.erase("annotation");
    call.erase("simple");
    body.push_back(call);
    statement["value"] = *out;
    body.push_back(statement);
  }
  node = body;
}

void alias_numpy_ufunc_outputs(nlohmann::json &ast)
{
  alias_ufunc_outputs_in(ast, ast["body"]);
}

// Python evaluates keywords in the order written, after the positionals.
static bool where_before_out(const nlohmann::json &call, std::size_t arity)
{
  if (call["args"].size() > arity)
    return false;
  for (const nlohmann::json &keyword :
       call.value("keywords", nlohmann::json::array()))
  {
    const nlohmann::json &arg = keyword["arg"];
    if (arg == "where" || arg == "out")
      return arg == "where";
  }
  return false;
}

static bool is_constant_array(const exprt &e)
{
  return e.id() == "array" &&
         std::all_of(
           e.operands().begin(), e.operands().end(), [](const exprt &x) {
             return x.is_constant() || is_constant_array(x);
           });
}

// f of the operands' elements at each index of the broadcast shape, from
// dimension depth on; a dimension of 1 or a missing leading one repeats.
exprt numpy_call_expr::broadcast_elements(
  const std::vector<exprt> &operands,
  const std::vector<std::size_t> &shape,
  const typet &leaf,
  std::size_t depth,
  const std::function<exprt(const std::vector<exprt> &)> &f)
{
  if (depth == shape.size())
    return f(operands);
  const std::size_t rest = shape.size() - depth;
  typet type = leaf;
  for (std::size_t d = shape.size(); d-- > depth;)
    type = array_typet(type, from_integer(shape[d], size_type()));
  exprt result("array", type);
  for (std::size_t i = 0; i < shape[depth]; ++i)
  {
    std::vector<exprt> elements;
    for (const exprt &v : operands)
    {
      const std::vector<int> dims =
        type_handler_.get_array_type_shape(v.type());
      const std::size_t index = !dims.empty() && dims.front() == 1 ? 0 : i;
      if (dims.size() < rest)
        elements.push_back(v);
      else if (is_constant_array(v))
        elements.push_back(v.operands()[index]);
      else
        elements.push_back(
          np_index(v, from_integer(index, size_type()), v.type().subtype()));
    }
    result.copy_to_operands(
      broadcast_elements(elements, shape, leaf, depth + 1, f));
  }
  return result;
}

static std::string numpy_shape(const std::vector<std::size_t> &shape)
{
  std::string text = "(";
  for (std::size_t i = 0; i < shape.size(); ++i)
    text += (i ? "," : "") + std::to_string(shape[i]);
  return text + (shape.size() == 1 ? ",)" : ")");
}

// Broadcasts shape with next in place; a dimension of 1 takes the other's,
// 0 included, as NumPy pairs (1,) with (0,).
static bool broadcast_into(
  std::vector<std::size_t> &shape,
  const std::vector<std::size_t> &next)
{
  if (next.size() > shape.size())
    shape.insert(shape.begin(), next.size() - shape.size(), 1);
  const std::size_t skip = shape.size() - next.size();
  for (std::size_t i = 0; i < next.size(); ++i)
  {
    std::size_t &dim = shape[skip + i];
    if (dim != next[i] && next[i] != 1 && dim != 1)
      return false;
    if (dim == 1)
      dim = next[i];
  }
  return true;
}

// The shape the operands broadcast to, which out=, the operand at
// out_index, must already have.
std::vector<std::size_t> numpy_call_expr::ufunc_shape(
  const std::vector<exprt> &operands,
  std::optional<std::size_t> out_index)
{
  std::vector<std::vector<std::size_t>> shapes;
  for (const exprt &operand : operands)
  {
    const std::vector<int> dims =
      type_handler_.get_array_type_shape(operand.type());
    shapes.emplace_back(dims.begin(), dims.end());
  }
  std::vector<std::size_t> shape;
  for (const std::vector<std::size_t> &next : shapes)
  {
    if (!broadcast_into(shape, next))
    {
      std::string listed;
      for (const std::vector<std::size_t> &s : shapes)
        listed += (listed.empty() ? "" : " ") + numpy_shape(s);
      throw numpy_ufunc_error(
        "ValueError",
        "operands could not be broadcast together with shapes " + listed);
    }
  }
  if (out_index && shapes[*out_index] != shape)
    throw numpy_ufunc_error(
      "ValueError",
      "non-broadcastable output operand with shape " +
        numpy_shape(shapes[*out_index]) +
        " doesn't match the broadcast shape " + numpy_shape(shape));
  return shape;
}

// What a call whose checks raised gives the unreachable assignment: a value
// of the target's array type, or of the first input's.
exprt numpy_call_expr::ufunc_error_value(
  const std::vector<exprt> &inputs,
  const typet &leaf)
{
  const exprt *lhs = converter_.current_lhs;
  if (lhs && lhs->type().is_array())
    return nondet_value(lhs->type(), "$ufunc$");
  const typet &input = inputs.front().type();
  return nondet_value(input.is_array() ? input : leaf, "$ufunc$");
}

// The check's condition on an element, for an element the mask selects.
exprt numpy_call_expr::selected_fault(
  const ufunc_check &check,
  const std::optional<exprt> &mask,
  const std::vector<exprt> &e,
  const std::vector<exprt> &elements)
{
  const exprt when = check.when(elements);
  return mask ? exprt(and_exprt(truth_of(e.back()), when)) : when;
}

// The mask and out= of a ufunc call, each evaluated once in Python's order,
// and the shape the operands broadcast to.
numpy_call_expr::ufunc_plan numpy_call_expr::plan_ufunc(
  const std::string &function,
  const std::vector<exprt> &inputs,
  const typet &leaf)
{
  const std::size_t n = inputs.size();
  ufunc_plan plan;
  if (where_before_out(call_, n))
    plan.mask = ufunc_mask(function);
  plan.out = ufunc_out(function, n, leaf);
  if (!where_before_out(call_, n))
    plan.mask = ufunc_mask(function);
  plan.operands = inputs;
  if (plan.out)
    plan.operands.push_back(plan.out->value);
  if (plan.mask)
    plan.operands.push_back(*plan.mask);
  plan.shape = ufunc_shape(
    plan.operands, plan.out ? std::optional<std::size_t>(n) : std::nullopt);
  return plan;
}

// f of the inputs at each index of their broadcast shape, as the ufunc
// computes it under where= and out=: an element the mask leaves out keeps
// what out= holds, or is any value without out=, as NumPy leaves it
// uninitialised.
exprt numpy_call_expr::apply_ufunc(
  const std::string &function,
  const std::vector<exprt> &inputs,
  const typet &leaf,
  const std::function<exprt(const std::vector<exprt> &)> &f,
  const ufunc_check *check)
{
  const std::size_t n = inputs.size();
  ufunc_plan plan;
  try
  {
    plan = plan_ufunc(function, inputs, leaf);
  }
  catch (const numpy_ufunc_error &error)
  {
    // Checked before anything is written, as NumPy checks it.
    raise_linalg(error.type, error.message, true_exprt());
    return ufunc_error_value(inputs, leaf);
  }
  const std::optional<ufunc_output> &out = plan.out;
  const std::optional<exprt> &mask = plan.mask;
  std::vector<exprt> &operands = plan.operands;
  const std::vector<std::size_t> &shape = plan.shape;
  for (exprt &operand : operands)
    if (!is_constant_array(operand))
      operand = bind_array_once(operand);
  const typet result_leaf = out ? array_leaf_type(out->value.type()) : leaf;
  exprt::operandst faults;
  const exprt result = broadcast_elements(
    operands, shape, result_leaf, 0, [&](const std::vector<exprt> &e) {
      const std::vector<exprt> elements(e.begin(), e.begin() + n);
      if (check)
        faults.push_back(selected_fault(*check, mask, e, elements));
      exprt value = f(elements);
      if (value.type() != result_leaf)
        value = typecast_exprt(value, result_leaf);
      if (!mask)
        return value;
      const exprt kept = out ? e[n] : nondet_value(result_leaf, "$uninit$");
      return exprt(if_exprt(truth_of(e.back()), value, kept));
    });
  // A selected element NumPy refuses raises before anything is written.
  if (check && !faults.empty())
    raise_linalg(check->type, check->message, or_exprt(faults));
  return retype_lhs(out ? write_out(out->target, result) : result);
}

// The mask where= gives; None masks every element out.
std::optional<exprt> numpy_call_expr::ufunc_mask(const std::string &function)
{
  const nlohmann::json *where = keyword_value(call_, "where");
  if (!where)
    return std::nullopt;
  if (is_none_literal(*where))
    return false_exprt();
  return mask_operand(function, tuples_as_lists(*where));
}

static std::string dtype_name(const typet &type)
{
  const type2tc kind = scalar_probe_type(type);
  if (is_bool_type(kind))
    return "bool";
  if (is_floatbv_type(kind))
    return "float" + type.width().as_string();
  const std::string width = type.width().as_string();
  return (is_unsignedbv_type(kind) ? "uint" : "int") + width;
}

// A comparison, ~, &, | or ^ in a mask is taken element-wise, as NumPy
// computes it over arrays; anything else is converted as an operand.
exprt numpy_call_expr::mask_operand(
  const std::string &function,
  const nlohmann::json &node)
{
  static const std::map<std::string, irep_idt> relations = {
    {"Lt", "<"},
    {"LtE", "<="},
    {"Gt", ">"},
    {"GtE", ">="},
    {"Eq", "="},
    {"NotEq", "notequal"}};
  static const std::map<std::string, irep_idt> connectives = {
    {"BitAnd", "and"}, {"BitOr", "or"}, {"BitXor", "xor"}};
  const std::string type = node.value("_type", "");
  const std::string op =
    type == "Compare" && node["ops"].size() == 1
      ? node["ops"][0].value("_type", "")
      : node.value("op", nlohmann::json::object()).value("_type", "");
  if (type == "Compare" && relations.count(op))
    return elementwise_relation(
      relations.at(op),
      {elementwise_operand(function, node["left"]),
       elementwise_operand(function, node["comparators"][0])});
  if (type == "BinOp" && connectives.count(op))
    return elementwise_relation(
      connectives.at(op),
      {boolean_mask(function, node["left"]),
       boolean_mask(function, node["right"])});
  if (type == "UnaryOp" && op == "Invert")
    return elementwise_relation(
      "not", {boolean_mask(function, node["operand"])});
  const exprt mask = elementwise_operand(function, node);
  const typet &leaf = array_leaf_type(mask.type());
  const type2tc kind = scalar_probe_type(leaf);
  if (!type_utils::is_number_type(kind))
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() where= of this argument is not supported");
  // NumPy converts a literal sequence to bool, but casts an array under the
  // safe rule, which only a bool array passes.
  if (
    mask.type().is_array() && !is_bool_type(kind) && type != "List" &&
    type != "Tuple")
    throw numpy_ufunc_error(
      "TypeError",
      "Cannot cast array data from dtype('" + dtype_name(leaf) +
        "') to dtype('bool') according to the rule 'safe'");
  return mask;
}

exprt numpy_call_expr::boolean_mask(
  const std::string &function,
  const nlohmann::json &node)
{
  const exprt mask = mask_operand(function, node);
  if (!is_bool_type(scalar_probe_type(array_leaf_type(mask.type()))))
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() where= with a bitwise operator on non-booleans is not supported");
  return mask;
}

// The operator id applied to the operands' elements at each index of their
// broadcast shape; numbers of different types are compared as doubles.
exprt numpy_call_expr::elementwise_relation(
  const irep_idt &id,
  std::vector<exprt> operands)
{
  const std::vector<std::size_t> shape = ufunc_shape(operands, std::nullopt);
  for (exprt &operand : operands)
    operand = bind_array_once(operand);
  return broadcast_elements(
    operands, shape, bool_type(), 0, [&](std::vector<exprt> e) {
      if (e.size() == 2 && e[0].type() != e[1].type())
        for (exprt &side : e)
          side = typecast_exprt(side, double_type());
      exprt result(id, bool_type());
      for (const exprt &side : e)
        result.copy_to_operands(side);
      return result;
    });
}

exprt numpy_call_expr::truth_of(const exprt &element)
{
  if (is_bool_type(python_expr::scalar_probe_type(element.type())))
    return element;
  exprt nonzero("notequal", bool_type());
  nonzero.copy_to_operands(element, gen_zero(element.type()));
  return nonzero;
}

// The node out= names, or the argument after the inputs, unwrapped from a
// one-element tuple; nullopt for out=None.
static std::optional<nlohmann::json>
out_node(const nlohmann::json &call, std::size_t arity)
{
  const nlohmann::json *keyword = keyword_value(call, "out");
  const nlohmann::json &args = call["args"];
  if (keyword && args.size() > arity)
    throw std::runtime_error(
      "TypeError: cannot specify 'out' as both a positional and keyword "
      "argument");
  if (!keyword && args.size() <= arity)
    return std::nullopt;
  nlohmann::json node = args.size() > arity ? args[arity] : *keyword;
  if (node.value("_type", "") == "Tuple")
  {
    if (node["elts"].size() != 1)
      throw numpy_ufunc_error(
        "ValueError",
        "The 'out' tuple must have exactly one entry per ufunc output");
    node = node["elts"][0];
  }
  if (is_none_literal(node))
    return std::nullopt;
  const std::string type = node.value("_type", "");
  if (type == "List" || type == "Tuple" || type == "Constant")
    throw numpy_ufunc_error("TypeError", "return arrays must be of ArrayType");
  return node;
}

// out= must be an ndarray, or a writable view of one.
void numpy_call_expr::reject_unwritable_out(const exprt &target)
{
  const numpy_ufunc_error not_array(
    "TypeError", "return arrays must be of ArrayType");
  if (target.type().is_array())
    return;
  if (!target.type().is_pointer())
    throw not_array;
  std::optional<python_list::strided_view_desc> view =
    python_list(converter_, call_).describe_strided_view(target);
  if (!view)
    throw not_array;
  if (view->readonly)
    throw numpy_ufunc_error("ValueError", "output array is read-only");
}

// The array out= names with its elements as the ufunc reads them; nullopt
// for out=None.
std::optional<numpy_call_expr::ufunc_output> numpy_call_expr::ufunc_out(
  const std::string &function,
  std::size_t arity,
  const typet &leaf)
{
  const std::optional<nlohmann::json> node = out_node(call_, arity);
  if (!node)
    return std::nullopt;
  const exprt target = out_operand(function, *node);
  reject_unwritable_out(target);
  const exprt value = copy_of_view(function, target).value_or(target);
  reject_non_numeric_elements(function, value.type());
  if (!has_constant_shape(value.type()))
    throw std::runtime_error(
      "TypeError: numpy." + function +
      " of an array whose shape is known only at run time is not supported");
  const typet &out_leaf = array_leaf_type(value.type());
  const type2tc kind = scalar_probe_type(leaf);
  const type2tc out_kind = scalar_probe_type(out_leaf);
  const bool narrows = (is_floatbv_type(kind) && !is_floatbv_type(out_kind)) ||
                       (!is_bool_type(kind) && is_bool_type(out_kind));
  if (narrows)
    throw numpy_ufunc_error(
      "TypeError",
      "Cannot cast ufunc '" + function + "' output from dtype('" +
        dtype_name(leaf) + "') to dtype('" + dtype_name(out_leaf) +
        "') with casting rule 'same_kind'");
  return ufunc_output{target, value};
}

// The out= operand as converted; a slice is bound to a temporary, as
// `v = a[1:]` binds it, so that it names the elements of `a` it covers.
exprt numpy_call_expr::out_operand(
  const std::string &function,
  const nlohmann::json &node)
{
  exprt *lhs = converter_.current_lhs;
  exprt view = nil_exprt();
  if (node.value("_type", "") == "Subscript")
  {
    symbolt &tmp = converter_.create_tmp_symbol(
      call_, "$out_view$", pointer_typet(double_type()), exprt());
    view = symbol_expr(tmp);
  }
  converter_.current_lhs = view.is_nil() ? nullptr : &view;
  const exprt target = converter_.get_expr(node);
  converter_.current_lhs = lhs;
  if (view.is_nil())
    return node.value("_type", "") == "Call" ? bind_array_once(target) : target;
  if (!target.type().is_pointer())
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() out= of this subscript is not supported");
  view.type() = target.type();
  code_declt decl(view);
  decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(decl);
  code_assignt assign(view, target);
  assign.location() = decl.location();
  converter_.add_instruction(assign);
  return view;
}

// Stores the result in the out= array, whole or through its view, and gives
// what the call returns.
exprt numpy_call_expr::write_out(const exprt &target, const exprt &result)
{
  const locationt location = converter_.get_location_from_decl(call_);
  if (!target.type().is_pointer())
  {
    code_assignt assign(target, result);
    assign.location() = location;
    converter_.add_instruction(assign);
    return target;
  }
  // Bound first, so an out= view overlapping an input reads it unchanged.
  const exprt value = bind_array_once(result);
  python_list list(converter_, call_);
  const python_list::strided_view_desc view =
    *list.describe_strided_view(target);
  const std::vector<int> shape =
    type_handler_.get_array_type_shape(value.type());
  std::size_t count = 1;
  for (int extent : shape)
    count *= extent;
  for (std::size_t flat = 0; flat < count; ++flat)
  {
    std::vector<std::size_t> digits(shape.size());
    for (std::size_t axis = shape.size(), rest = flat; axis-- > 0;)
    {
      digits[axis] = rest % shape[axis];
      rest /= shape[axis];
    }
    std::vector<exprt> index;
    exprt element = value;
    for (std::size_t digit : digits)
    {
      index.push_back(from_integer(digit, signedbv_typet(64)));
      element = np_index(
        element, from_integer(digit, size_type()), element.type().subtype());
    }
    code_assignt assign(list.view_element(view, index), element);
    assign.location() = location;
    converter_.add_instruction(assign);
  }
  return value;
}

// `np.exp(x)` of a number or a numeric array known only at run time, and of
// any operand under where= or out=.
std::optional<exprt>
numpy_call_expr::try_runtime_math(const std::string &function)
{
  if (!bounded_math::has_runtime_model(function))
    return std::nullopt;
  if (masks_or_writes(call_, 1))
  {
    reject_ufunc_keywords_and_arity(call_, function, 1);
    if (
      std::optional<exprt> result =
        elementwise_math(function, tuples_as_lists(call_["args"][0])))
      return result;
    throw std::runtime_error(
      "TypeError: numpy." + function + " of this argument is not supported");
  }
  if (call_["args"].size() != 1 || unhandled_ufunc_keyword(call_))
    return std::nullopt;
  const nlohmann::json &arg = call_["args"][0];
  const std::string type = arg.value("_type", "");
  numeric_value constant;
  if (
    type == "List" || type == "Tuple" ||
    try_extract_numeric_constant(arg, constant))
    return std::nullopt;
  if (std::optional<exprt> result = elementwise_math(function, arg))
    return result;
  if (json_utils::ast_contains_call(arg))
    throw std::runtime_error(
      "TypeError: numpy." + function +
      " of a call that does not return a number is not supported");
  return std::nullopt;
}

// The function of a number, or of each element of an array or a view, known
// only at run time; nullopt when the argument holds no numbers.
std::optional<exprt> numpy_call_expr::elementwise_math(
  const std::string &function,
  const nlohmann::json &arg)
{
  const exprt x = elementwise_operand(function, arg);
  if (!type_utils::is_number_type(array_leaf_type(x.type())))
    return std::nullopt;
  return apply_ufunc(
    function, {x}, double_type(), [&](const std::vector<exprt> &element) {
      return bounded_math(converter_, call_)
        .runtime(function, element[0], math_module::numpy);
    });
}

// The argument of an element-wise ufunc, a view copied out.
exprt numpy_call_expr::elementwise_operand(
  const std::string &function,
  const nlohmann::json &arg)
{
  // Converting a view operand with current_lhs set would retype the target.
  exprt *lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  const exprt operand = converter_.get_expr(arg);
  converter_.current_lhs = lhs;
  const exprt x = copy_of_view(function, operand).value_or(operand);
  reject_non_numeric_elements(function, x.type());
  if (!has_constant_shape(x.type()))
    throw std::runtime_error(
      "TypeError: numpy." + function +
      " of an array whose shape is known only at run time is not supported");
  // A number or a call is evaluated here, in argument order; an array is
  // read when the ufunc runs, after every argument, as NumPy reads it.
  if (x.id() == "code" || (!x.type().is_array() && !x.is_constant()))
    return bind_once(x);
  return x;
}

// The elements of a view with constant axes, in row-major order.
std::optional<exprt>
numpy_call_expr::copy_of_view(const std::string &function, const exprt &operand)
{
  if (!operand.type().is_pointer())
    return std::nullopt;
  python_list list(converter_, call_);
  const std::optional<python_list::strided_view_desc> view =
    list.describe_strided_view(operand);
  if (!view)
    return std::nullopt;
  if (axes_are_symbolic(view->axes))
    throw std::runtime_error(
      "TypeError: numpy." + function +
      " of a view whose shape is known only at run time is not supported");
  return list.copy_strided_view(
    *view, from_integer(0, size_type()), view->axes);
}

void numpy_call_expr::reject_non_numeric_elements(
  const std::string &function,
  const typet &type)
{
  const typet &leaf = array_leaf_type(type);
  if (type.is_array() && leaf == char_type())
    throw std::runtime_error(
      "TypeError: numpy." + function + " of a string array is not supported");
  if (is_complex_type(leaf))
    throw std::runtime_error(
      "TypeError: numpy." + function + " of a complex " +
      (type.is_array() ? "array" : "number") + " is not supported");
}

exprt numpy_call_expr::bind_array_once(const exprt &array)
{
  if (!array.type().is_array() || array.is_symbol())
    return array;
  return bind_once(array);
}

exprt numpy_call_expr::bind_once(const exprt &value)
{
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$math_array$", value.type(), exprt());
  const exprt symbol = symbol_expr(tmp);
  code_declt decl(symbol);
  decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(decl);
  // The type probe of an assignment converts its value again for real; only
  // the type is wanted here, so a call it binds must not run twice.
  if (converter_.in_type_probe())
    return symbol;
  if (value.id() == "code" && value.get("statement") == "function_call")
  {
    code_function_callt call = to_code_function_call(to_code(value));
    call.lhs() = symbol;
    converter_.add_instruction(call);
  }
  else
  {
    code_assignt assign(symbol, value);
    assign.location() = decl.location();
    converter_.add_instruction(assign);
  }
  return symbol;
}

exprt numpy_call_expr::retype_lhs(const exprt &result)
{
  if (result.type().is_array() && converter_.current_lhs)
  {
    converter_.current_lhs->type() = result.type();
    converter_.update_symbol(*converter_.current_lhs);
  }
  return result;
}

// `np.isnan(x)`, `np.isinf(a)`, `np.isfinite(a[1:])`: a number, or each
// element of a numeric array or view of concrete shape.
std::optional<exprt>
numpy_call_expr::try_float_predicate(const std::string &function)
{
  if (!bounded_math::is_float_predicate(function))
    return std::nullopt;
  reject_ufunc_keywords_and_arity(call_, function, 1, false);
  const exprt x =
    elementwise_operand(function, tuples_as_lists(call_["args"][0]));
  if (!type_utils::is_number_type(array_leaf_type(x.type())))
    throw std::runtime_error(
      "TypeError: numpy." + function + " of this argument is not supported");
  return apply_ufunc(
    function, {x}, bool_type(), [&](const std::vector<exprt> &element) {
      return bounded_math(converter_, call_)
        .float_predicate(function, element[0]);
    });
}

// `np.exp(0.3)`, `np.sin(-1.0)`: a numeric literal argument.
std::optional<exprt> numpy_call_expr::try_numpy_math_constant()
{
  const std::string &function = function_id_.get_function();
  numeric_value value;
  if (
    !is_supported_numpy_unary_math(function) || call_["args"].size() != 1 ||
    !try_extract_numeric_constant(call_["args"][0], value))
    return std::nullopt;
  return numpy_math_value(function, to_double(value));
}

// A literal 1-D or 2-D list of numbers as an array of f of each element;
// nullopt for anything else.
static std::optional<exprt> numeric_list_array(
  const nlohmann::json &arg,
  const std::function<exprt(double)> &f)
{
  std::vector<std::vector<numeric_value>> rows;
  std::vector<numeric_value> row;
  const bool flat = try_extract_numeric_1d_list(arg, row);
  if (flat)
    rows.push_back(row);
  else if (!try_extract_numeric_2d_list(arg, rows))
    return std::nullopt;
  std::vector<exprt> results;
  for (const auto &values : rows)
  {
    exprt array(
      "array",
      array_typet(double_type(), from_integer(values.size(), size_type())));
    for (const numeric_value &value : values)
      array.copy_to_operands(f(to_double(value)));
    results.push_back(array);
  }
  if (flat)
    return results.front();
  exprt matrix(
    "array",
    array_typet(
      results.front().type(), from_integer(rows.size(), size_type())));
  for (const exprt &result : results)
    matrix.copy_to_operands(result);
  return matrix;
}

// The function applied to each element of a literal 1-D or 2-D list.
exprt numpy_call_expr::numpy_math_list(
  const std::string &function,
  const nlohmann::json &arg)
{
  if (std::optional<exprt> array = numeric_list_array(arg, [&](double x) {
        return numpy_math_value(function, x);
      }))
    return *array;
  throw std::runtime_error("Unsupported Numpy call: " + function);
}

// A literal list of numbers, or np.array of one, as a constant array, so
// that its elements fold where the model only relates elements read at run
// time.
std::optional<exprt>
numpy_call_expr::literal_array_operand(const nlohmann::json &arg)
{
  nlohmann::json node = tuples_as_lists(arg);
  const nlohmann::json func = node.value("func", nlohmann::json::object());
  const nlohmann::json module = func.value("value", nlohmann::json::object());
  const std::string attr = func.value("attr", "");
  if (
    node.value("_type", "") == "Call" &&
    (attr == "array" || attr == "asarray") &&
    module.value("_type", "") == "Name" &&
    is_imported_numpy_module_alias(converter_.ast(), module.value("id", "")) &&
    node["args"].size() == 1 &&
    node.value("keywords", nlohmann::json::array()).empty())
    node = tuples_as_lists(node["args"][0]);
  return numeric_list_array(
    node, [](double x) { return from_double(x, double_type()); });
}

typet numpy_call_expr::get_typet_from_dtype() const
{
  const auto parsed = numpy_dtype_from_name(get_dtype());
  return parsed ? parsed->element_type() : typet();
}

// The longest string at the leaves of @p list, at least 1, which NumPy
// stores as a fixed-width `<U{n}` array; nullopt unless every leaf is a
// string literal.
static std::optional<std::size_t> numpy_string_width(const nlohmann::json &list)
{
  std::size_t width = 0;
  bool any = false;
  for (const auto &elt : list.value("elts", nlohmann::json::array()))
  {
    std::optional<std::size_t> leaf;
    if (elt.value("_type", std::string()) == "List")
      leaf = numpy_string_width(elt);
    else if (is_numpy_string_literal(elt))
    {
      const std::string text = elt["value"].get<std::string>();
      if (std::any_of(text.begin(), text.end(), [](unsigned char c) {
            return c == 0 || c > 127;
          }))
        throw std::runtime_error(
          "TypeError: a numpy string array of non-ASCII or NUL characters is "
          "not supported");
      leaf = text.size();
    }
    if (!leaf)
      return std::nullopt;
    width = std::max(width, *leaf);
    any = true;
  }
  return any ? std::optional<std::size_t>(std::max<std::size_t>(width, 1))
             : std::nullopt;
}

// `float("nan") + 1j`: a complex leaf with no constant value.
static bool has_computed_complex_leaf(const nlohmann::json &list)
{
  const auto &elts = list.value("elts", nlohmann::json::array());
  return std::any_of(elts.begin(), elts.end(), [](const nlohmann::json &elt) {
    scalar_value value;
    if (elt.value("_type", std::string()) == "List")
      return has_computed_complex_leaf(elt);
    return elt.value("_type", std::string()) == "BinOp" &&
           json_utils::ast_contains_call(elt) &&
           !try_extract_scalar_constant(elt, value);
  });
}

static bool has_string_leaf(const nlohmann::json &list)
{
  const auto &elts = list.value("elts", nlohmann::json::array());
  return std::any_of(elts.begin(), elts.end(), [](const nlohmann::json &elt) {
    return elt.value("_type", std::string()) == "List"
             ? has_string_leaf(elt)
             : is_numpy_string_literal(elt);
  });
}

std::optional<std::size_t>
numpy_literal_string_width(const nlohmann::json &call)
{
  return call["args"].empty() ? std::nullopt
                              : numpy_string_width(call["args"][0]);
}

static bool has_complex_leaf(const nlohmann::json &list)
{
  for (const auto &elt : list.value("elts", nlohmann::json::array()))
  {
    scalar_value value;
    const bool complex =
      elt.value("_type", std::string()) == "List"
        ? has_complex_leaf(elt)
        : try_extract_scalar_constant(elt, value) && value.is_complex;
    if (complex)
      return true;
  }
  return false;
}

static nlohmann::json as_complex_leaves(const nlohmann::json &list)
{
  nlohmann::json out = list;
  for (auto &elt : out["elts"])
  {
    scalar_value value;
    if (elt.value("_type", std::string()) == "List")
      elt = as_complex_leaves(elt);
    else if (try_extract_scalar_constant(elt, value))
      elt = to_json_constant(
        make_complex_scalar(value.value.real(), value.value.imag()));
    else
      throw std::runtime_error(
        "TypeError: a numpy complex array element must be a numeric literal");
  }
  return out;
}

// A literal holding a complex number is a complex array: every element,
// real ones included, becomes a complex constant.
static std::optional<nlohmann::json>
complex_literal_leaves(const nlohmann::json &list)
{
  if (!has_complex_leaf(list))
    return std::nullopt;
  return as_complex_leaves(list);
}

// Numbers keep the literal's 64-bit storage: an int8 array would read as a
// string, and NumPy compares a float32 element with a Python float in
// float32, which a narrower storage alone would not reproduce.
// A string literal's element: an explicit `U<n>` fixes the width, and
// np.full(n, fill, dtype=str) stores in `<U1`, as NumPy takes the width from
// the empty descriptor rather than the fill.
typet numpy_call_expr::string_element_type(std::size_t literal_width) const
{
  const auto parsed = numpy_dtype_from_name(get_dtype());
  const bool is_string = parsed && parsed->kind == numpy_dtypet::kindt::string;
  if (is_string && parsed->bits)
    return type_handler_.build_array(char_type(), parsed->bits / 32 + 1);
  const bool full_without_width =
    is_string && call_["func"].value("attr", "") == "full";
  return type_handler_.build_array(
    char_type(), full_without_width ? 2 : literal_width + 1);
}

typet numpy_call_expr::constructor_element_type(
  const nlohmann::json &list) const
{
  if (std::optional<std::size_t> width = numpy_string_width(list))
    return string_element_type(*width);
  if (has_computed_complex_leaf(list))
    throw std::runtime_error(
      "TypeError: a numpy array of computed complex elements is not supported");
  if (has_string_leaf(list))
    throw std::runtime_error(
      "TypeError: a numpy array mixing strings with numbers is not supported");
  const std::string dtype = get_dtype();
  if (has_complex_leaf(list) || is_numpy_complex_dtype(dtype))
    return dtype == "complex64" ? typet(get_complex64_struct_type())
                                : typet(get_complex_struct_type());
  // int64, float64 and bool are what the literal already converts to.
  if (
    dtype.empty() || dtype == "int64" || dtype == "float64" || dtype == "bool")
    return typet();
  return get_typet_from_dtype();
}

exprt numpy_call_expr::with_element_type(
  const nlohmann::json &list,
  const std::function<exprt(const nlohmann::json &)> &build)
{
  const nlohmann::json literal = complex_literal_leaves(list).value_or(list);
  const typet saved = converter_.numpy_element_type;
  converter_.numpy_element_type = constructor_element_type(literal);
  try
  {
    exprt result = build(literal);
    converter_.numpy_element_type = saved;
    return result;
  }
  catch (...)
  {
    converter_.numpy_element_type = saved;
    throw;
  }
}

exprt numpy_call_expr::typed_static_array(
  const nlohmann::json &list,
  const typet &shape)
{
  return with_element_type(list, [&](const nlohmann::json &literal) {
    return converter_.get_static_array(literal, shape);
  });
}

// Checks if two shapes are broadcast-compatible.
// Two dimensions are compatible if they are equal or if one of them is 1.
bool is_broadcastable(
  const std::vector<int> &shape1,
  const std::vector<int> &shape2)
{
  int s1 = shape1.size() - 1;
  int s2 = shape2.size() - 1;

  // Compare dimensions from rightmost (inner) to leftmost (outer)
  while (s1 >= 0 || s2 >= 0)
  {
    // If a shape lacks a dimension, assume its size is 1.
    int d1 = (s1 >= 0) ? shape1[s1] : 1;
    int d2 = (s2 >= 0) ? shape2[s2] : 1;

    // Check if dimensions are compatible (either equal or one is 1)
    if (d1 != d2 && d1 != 1 && d2 != 1)
      return false;

    --s1;
    --s2;
  }
  return true;
}

bool is_broadcastable(
  const std::vector<std::size_t> &shape1,
  const std::vector<std::size_t> &shape2)
{
  std::vector<int> lhs(shape1.begin(), shape1.end());
  std::vector<int> rhs(shape2.begin(), shape2.end());
  return is_broadcastable(lhs, rhs);
}

void numpy_call_expr::broadcast_check(const nlohmann::json &operands) const
{
  // solve checks its operands' shapes itself and raises NumPy's errors.
  if (function_id_.get_function() == "solve")
    return;
  std::vector<std::size_t> previous_shape;
  bool is_first_operand = true;

  for (const auto &op : operands)
  {
    std::vector<std::size_t> current_shape;
    if (op.is_object() && op.contains("_type"))
    {
      const std::string type = op["_type"].get<std::string>();
      if (type == "Name")
      {
        symbol_id sid = converter_.create_symbol_id();
        sid.set_object(op["id"].get<std::string>());
        symbolt *s = converter_.find_symbol(sid.to_string());
        assert(s);
        const auto dims =
          converter_.type_handler_.get_array_type_shape(s->get_type());
        current_shape.assign(dims.begin(), dims.end());
      }
      else if (is_list_node(op))
      {
        if (!get_literal_shape(op, current_shape))
          current_shape.clear();
      }
      else if (type == "Constant" || type == "UnaryOp")
      {
        scalar_value scalar;
        if (try_extract_scalar_constant(op, scalar))
          current_shape.clear();
      }
    }

    if (!is_first_operand)
    {
      if (!is_broadcastable(previous_shape, current_shape))
      {
        throw std::runtime_error(
          "operands could not be broadcast together with shapes " +
          format_shape(previous_shape) + " " + format_shape(current_shape));
      }
    }
    else
    {
      is_first_operand = false;
    }

    previous_shape = current_shape;
  }
}

template <typename T>
T get_constant_value(const nlohmann::json &node)
{
  // Bignum literal (issue #4642): a tagged Constant has a null `value`, and
  // node["value"].get<T>() below would raise an opaque nlohmann type_error.
  // Surface the curated overflow diagnostic instead so the user sees the
  // same message they get from get_literal.
  auto reject_bigint = [](const nlohmann::json &c) {
    if (c.contains("_bigint"))
      throw python_int_overflow_excp(
        "Python int overflow: literal " + c["_bigint"].get<std::string>() +
        " does not fit in 64-bit int. ESBMC approximates Python int as a "
        "fixed-width bitvector; arbitrary-precision int support is tracked in "
        "issue #4642.");
  };
  if (node["_type"] == "Constant")
  {
    reject_bigint(node);
    return node["value"].get<T>();
  }
  else if (node["_type"] == "UnaryOp" && node["operand"]["_type"] == "Constant")
  {
    reject_bigint(node["operand"]);
    std::string op_type = node["op"]["_type"];
    T val = node["operand"]["value"].get<T>();

    if (op_type == "USub")
      return -val;
    else if (op_type == "UAdd")
      return val;
    else
    {
      log_error("get_constant_value: Unsupported unary operator '{}'", op_type);
      abort();
    }
  }
  else
  {
    log_error(
      "get_constant_value: Expected Constant or UnaryOp with Constant operand, "
      "got '{}'",
      node.dump());
    abort();
  }
}

exprt numpy_call_expr::return_retyped_or_temp(exprt value)
{
  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = value.type();
    converter_.update_symbol(*converter_.current_lhs);
    return value;
  }

  symbolt &tmp = converter_.create_tmp_symbol(
    call_, "$compound-literal$", value.type(), value);
  exprt tmp_expr = symbol_expr(tmp);
  code_declt decl(tmp_expr);
  decl.operands().push_back(value);
  converter_.add_instruction(decl);
  return tmp_expr;
}

exprt numpy_call_expr::build_default_axis_transpose_expr(
  const exprt &source_expr,
  const std::string &error_message)
{
  std::vector<int> shape =
    type_handler_.get_array_type_shape(source_expr.type());
  if (shape.empty())
    throw std::runtime_error(error_message);

  exprt transposed = build_numpy_axis_permuted_expr(
    type_handler_, source_expr, shape, reversed_numpy_axes(shape.size()));
  return return_retyped_or_temp(transposed);
}

std::optional<exprt> numpy_call_expr::try_transpose_decayed_2d_param(
  const nlohmann::json &arg,
  typet t)
{
  // Not a fully nested 2-D array type -- most commonly a 2-D parameter,
  // whose C-ABI row-pointer decay (register_function_argument) loses the
  // outer dimension the caller's single pointer-unwrap can recover. Nothing
  // to do for an already fully-nested (e.g. local-array) type.
  if (t.is_array() && t.subtype().is_array())
    return std::nullopt;

  // Rebuild a genuine nested array from the parameter's tracked full shape
  // (numpy_param_shapes_) and materialize the transposed value directly
  // (rather than falling into the caller's own fully-nested-array branch,
  // whose current_lhs-set path re-derives its C-call argument from
  // call_["args"][0] itself -- the original decayed-pointer expression, not
  // this rebuilt one -- and crashes dereferencing it as the row-typed
  // pointer transpose()/transpose_double() expect). nullopt for anything
  // the descriptor materialization declines (rank 1, non-2-D, or not a
  // tracked array at all).
  auto materialized = converter_.build_numpy_descriptor_materialized_elements(
    arg, "TypeError: numpy.transpose currently supports up to 2D arrays");
  if (!materialized || materialized->first.size() != 2)
    return std::nullopt;

  // materialized->second can be empty (a (2, 0)/(0, 2)-shaped parameter),
  // which build_numpy_shape_array_value's own elems.front() would crash on;
  // resolve the element type from the tracked array's own descriptor type
  // instead, the same fallback build_numpy_descriptor_materialized_array
  // uses for the same reason.
  typet elem_type;
  if (materialized->second.empty())
  {
    const std::string root_id =
      converter_.resolve_name_symbol_id(arg["id"].get<std::string>());
    std::optional<typet> empty_elem_type =
      converter_.get_numpy_descriptor_element_type(root_id);
    if (!empty_elem_type)
      return std::nullopt;
    elem_type = *empty_elem_type;
  }
  else
    elem_type = materialized->second.front().type();

  exprt full_array = build_numpy_shape_array_value(
    materialized->first, materialized->second, elem_type, type_handler_);

  // build_numpy_axis_swapped_2d_expr indexes its source_expr once per
  // output element (np_index(source_expr, r, ...) then np_index(..., c,
  // ...)); done straight against full_array (an un-symbol'd literal, unlike
  // this same call's other callers, which always pass an already-
  // materialized Name lookup) that reaches BMC as an index into an
  // anonymous compound literal and trips a dereference assertion. Route it
  // through a named temporary first, the same fix the temp-symbol path
  // below already applies to its own (post-swap) result.
  symbolt &full_tmp = converter_.create_tmp_symbol(
    call_, "$compound-literal$", full_array.type(), full_array);
  exprt full_tmp_expr = symbol_expr(full_tmp);
  code_declt full_decl(full_tmp_expr);
  full_decl.operands().push_back(full_array);
  converter_.add_instruction(full_decl);

  std::vector<int> shape(
    materialized->first.begin(), materialized->first.end());
  exprt transposed =
    build_numpy_axis_swapped_2d_expr(type_handler_, full_tmp_expr, shape);

  // With an assignment target, retype it and return the value directly --
  // the same "folded literal" shape create_expr_from_call's own
  // constant-fold branch uses.
  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = transposed.type();
    converter_.update_symbol(*converter_.current_lhs);
    return transposed;
  }

  symbolt &tmp = converter_.create_tmp_symbol(
    call_, "$compound-literal$", transposed.type(), transposed);
  exprt tmp_expr = symbol_expr(tmp);
  code_declt decl(tmp_expr);
  decl.operands().push_back(transposed);
  converter_.add_instruction(decl);
  return tmp_expr;
}

std::optional<exprt> numpy_call_expr::try_transpose_name_arg(
  const nlohmann::json &arg,
  const exprt &arg_expr)
{
  typet t = arg_expr.type();
  if (t.is_pointer() && t.subtype().is_array())
    t = t.subtype();

  if (std::optional<exprt> from_param = try_transpose_decayed_2d_param(arg, t))
    return from_param;

  if (t.is_array() && t.subtype().is_array())
  {
    std::vector<int> shape = type_handler_.get_array_type_shape(t);
    if (shape.size() != 2)
    {
      return build_default_axis_transpose_expr(
        arg_expr,
        "TypeError: numpy.transpose currently supports fixed-shape arrays");
    }

    typet base_type = t.subtype().subtype();

    // The C-call path below writes its result through *current_lhs (built
    // as an output-buffer pointer, not a return value), so it requires a
    // real assignment target to already exist. A type-only probe of this
    // same call (e.g. resolve_call_argument_array_type, run before the
    // target symbol is even created) has none yet; build the transposed
    // value directly instead, the same current_lhs-free way
    // handle_axis_permutation_view_call's own general axis swap already
    // does (regression: array_return_descriptor_success crashed
    // dereferencing a null current_lhs here).
    if (!converter_.current_lhs)
    {
      // Materialize into a named temporary rather than returning the raw
      // nested-literal value directly: an un-symbol'd 2-D literal read
      // straight back through a subscript (any_subscript_array_needs_copy_'s
      // row-by-row copy, triggered by a non-symbol RHS) tripped a bitwuzla
      // array-store width assertion downstream.
      exprt transposed =
        build_numpy_axis_swapped_2d_expr(type_handler_, arg_expr, shape);
      symbolt &tmp = converter_.create_tmp_symbol(
        call_, "$compound-literal$", transposed.type(), transposed);
      exprt tmp_expr = symbol_expr(tmp);
      code_declt decl(tmp_expr);
      decl.operands().push_back(transposed);
      converter_.add_instruction(decl);
      return tmp_expr;
    }

    const bool is_float = is_floatbv_type(scalar_probe_type(base_type));
    function_id_.set_function(is_float ? "transpose_double" : "transpose");

    code_function_callt call =
      to_code_function_call(to_code(function_call_expr::get()));

    typet result_row_type = type_handler_.build_array(base_type, shape[0]);
    typet result_type = type_handler_.build_array(result_row_type, shape[1]);
    converter_.current_lhs->type() = result_type;
    converter_.update_symbol(*converter_.current_lhs);

    auto &args = call.arguments();
    typet flat_ptr_type =
      pointer_typet(is_float ? base_type : long_long_int_type());
    if (!args.empty())
      args[0] = python_expr::build_plain_typecast(args[0], flat_ptr_type);

    exprt row0 = np_index(
      *converter_.current_lhs,
      from_integer(0, size_type()),
      result_type.subtype());
    exprt elem00 = np_index(row0, from_integer(0, size_type()), base_type);
    args.push_back(
      python_expr::build_plain_typecast(np_address_of(elem00), flat_ptr_type));
    args.push_back(from_integer(shape[0], int_type()));
    args.push_back(from_integer(shape[1], int_type()));
    return call;
  }

  if (t.is_array())
  {
    if (converter_.current_lhs)
    {
      converter_.current_lhs->type() = t;
      converter_.update_symbol(*converter_.current_lhs);
    }
    return arg_expr;
  }

  return std::nullopt;
}

exprt numpy_call_expr::create_expr_from_call()
{
  nlohmann::json expr;
  const bool allow_numpy_fold = numpy_constant_folding_enabled();

  // Resolve variables if they are names
  auto resolve_var = [this](nlohmann::json &var) {
    if (var["_type"] == "Name")
    {
      // A function parameter has no Assign declaration, so find_var_decl()
      // returns its own "arg" AST node (no "value" field) rather than
      // nlohmann::json{}. Resolve into a local first and only commit it to
      // var on success: overwriting var unconditionally left a parameter
      // permanently corrupted to that "arg" node once this early-outs,
      // which get_expr() then rejects as an unsupported expression instead
      // of converting the parameter's own (already correctly bound) symbol
      // (regression: array_return_descriptor_success).
      nlohmann::json decl = json_utils::find_var_decl(
        var["id"], converter_.current_function_name(), converter_.ast());
      if (!decl.contains("value") || !decl["value"].is_object())
        return;
      var = std::move(decl);

      if (var["value"]["_type"] == "Call")
      {
        // `y = make()` where make() is a pure, zero/param user function
        // that itself returns a numpy array (e.g. `def make(): return
        // np.array(...)`): not a direct numpy constructor call, so inline
        // it the same way a reducer's own nested-call argument is (see
        // try_inline_pure_call_arg) before falling back to the generic
        // "first argument" heuristic below.
        nlohmann::json call_value = try_inline_pure_call_arg(var["value"]);
        if (
          std::optional<nlohmann::json> materialized =
            materialize_numpy_constructor_array(call_value, converter_.ast()))
          var = std::move(*materialized);
        else if (is_numpy_constructor_call_by_name(call_value))
          var = call_value;
        else if (call_value.contains("args") && !call_value["args"].empty())
          var = call_value["args"][0];
        else
          var = call_value;
      }
      else
      {
        var = var["value"];
      }
    }
  };

  auto make_constant_expr = [this](const auto &value) {
    nlohmann::json out;
    out["_type"] = "Constant";
    out["value"] = value;
    return converter_.get_expr(out);
  };

  auto extract_shape_dims = [](const nlohmann::json &shape_node) {
    std::vector<std::size_t> dims;
    if (
      shape_node.is_object() && shape_node.contains("_type") &&
      shape_node["_type"] == "Constant" && shape_node.contains("value") &&
      shape_node["value"].is_number_integer())
    {
      dims.push_back(shape_node["value"].get<std::size_t>());
      return dims;
    }

    if (
      shape_node.is_object() && shape_node.contains("_type") &&
      (shape_node["_type"] == "Tuple" || shape_node["_type"] == "List") &&
      shape_node.contains("elts") && shape_node["elts"].is_array())
    {
      for (const auto &elem : shape_node["elts"])
      {
        if (
          !elem.is_object() || !elem.contains("_type") ||
          elem["_type"] != "Constant" || !elem.contains("value") ||
          !elem["value"].is_number_integer())
        {
          dims.clear();
          return dims;
        }
        dims.push_back(elem["value"].get<std::size_t>());
      }
    }

    return dims;
  };

  const std::string &function = function_id_.get_function();

  if (
    function == "sum" || function == "prod" || function == "min" ||
    function == "max" || function == "mean" || function == "argmin" ||
    function == "argmax")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy." + function + "() missing argument");

    nlohmann::json arg = try_inline_pure_call_arg(call_["args"][0]);
    resolve_var(arg);
    materialize_inline_numpy_constructor_call(arg, converter_.ast());
    resolve_literal_numpy_row_or_col_view(arg, converter_);

    std::vector<numeric_value> values_1d;
    std::vector<std::vector<numeric_value>> values_2d;
    std::vector<numeric_value> values;
    if (try_extract_numeric_1d_list(arg, values_1d))
      values = values_1d;
    else if (try_extract_numeric_2d_list(arg, values_2d))
    {
      for (const auto &row : values_2d)
        values.insert(values.end(), row.begin(), row.end());
    }
    else
    {
      numeric_value scalar;
      if (!try_extract_numeric_constant(arg, scalar))
        throw std::runtime_error(
          "TypeError: numpy." + function +
          "() currently supports constant numeric inputs only");
      values.push_back(scalar);
    }

    if (values.empty())
    {
      if (function == "sum")
        return make_constant_expr(0);
      if (function == "prod")
        return make_constant_expr(1);
      throw std::runtime_error(
        "ValueError: numpy." + function + "() arg is an empty sequence");
    }

    const bool any_float =
      std::any_of(values.begin(), values.end(), [](const numeric_value &v) {
        return !v.is_int;
      });

    if (function == "argmin" || function == "argmax")
    {
      std::size_t best_idx = 0;
      double best = to_double(values[0]);
      for (std::size_t i = 1; i < values.size(); ++i)
      {
        const double current = to_double(values[i]);
        if (
          (function == "argmin" && current < best) ||
          (function == "argmax" && current > best))
        {
          best = current;
          best_idx = i;
        }
      }
      return make_constant_expr(static_cast<int64_t>(best_idx));
    }

    double accum = 0.0;
    bool first_value = true;
    for (const auto &value : values)
    {
      const double current = to_double(value);
      if (function == "sum" || function == "mean")
      {
        accum += current;
      }
      else if (function == "prod")
      {
        if (first_value)
          accum = 1.0;
        accum *= current;
      }
      else if (function == "min")
      {
        if (first_value)
          accum = current;
        else
          accum = std::min(accum, current);
      }
      else if (function == "max")
      {
        if (first_value)
          accum = current;
        else
          accum = std::max(accum, current);
      }
      first_value = false;
    }

    if (function == "mean")
      return make_constant_expr(accum / static_cast<double>(values.size()));
    if (function == "min" || function == "max")
    {
      if (any_float)
        return make_constant_expr(accum);
      return make_constant_expr(static_cast<int64_t>(std::llround(accum)));
    }
    if (any_float)
      return make_constant_expr(accum);
    return make_constant_expr(static_cast<int64_t>(std::llround(accum)));
  }

  if (function == "where")
  {
    if (call_["args"].size() != 3)
      throw std::runtime_error("TypeError: numpy.where() expects 3 arguments");

    nlohmann::json cond = call_["args"][0];
    nlohmann::json x = call_["args"][1];
    nlohmann::json y = call_["args"][2];
    resolve_var(cond);
    resolve_var(x);
    resolve_var(y);

    scalar_value cond_scalar;
    if (try_extract_scalar_constant(cond, cond_scalar))
      return converter_.get_expr(cond_scalar.value.real() != 0.0 ? x : y);

    std::vector<scalar_value> cond_values;
    if (!try_extract_scalar_1d_list(cond, cond_values))
      throw std::runtime_error(
        "TypeError: numpy.where() currently supports constant 1D conditions");

    nlohmann::json out;
    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (std::size_t i = 0; i < cond_values.size(); ++i)
    {
      const bool choose_x = cond_values[i].value.real() != 0.0;
      const nlohmann::json &chosen =
        choose_x ? (x["_type"] == "List" ? x["elts"][i] : x)
                 : (y["_type"] == "List" ? y["elts"][i] : y);
      out["elts"].push_back(chosen);
    }
    return converter_.get_expr(out);
  }

  if (function == "logical_not")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy.logical_not() missing argument");

    nlohmann::json arg = call_["args"][0];
    resolve_var(arg);

    scalar_value scalar;
    if (try_extract_scalar_constant(arg, scalar))
      return make_constant_expr(scalar.value.real() == 0.0);

    std::vector<scalar_value> values;
    if (!try_extract_scalar_1d_list(arg, values))
      throw std::runtime_error(
        "TypeError: numpy.logical_not() currently supports constant 1D inputs");

    nlohmann::json out;
    out["_type"] = "List";
    out["elts"] = nlohmann::json::array();
    for (const auto &value : values)
      out["elts"].push_back(
        {{"_type", "Constant"}, {"value", value.value.real() == 0.0}});
    return converter_.get_expr(out);
  }

  if (
    function == "full" || function == "eye" || function == "identity" ||
    function == "linspace")
  {
    if (function == "full")
    {
      if (call_["args"].size() != 2)
        throw std::runtime_error("TypeError: numpy.full() expects 2 arguments");

      nlohmann::json shape = call_["args"][0];
      nlohmann::json fill_value = call_["args"][1];
      resolve_var(shape);
      resolve_var(fill_value);
      reject_array_full_fill(fill_value);

      const auto dims = extract_shape_dims(shape);
      if (dims.empty())
      {
        if (
          shape.is_object() && shape.contains("_type") &&
          shape["_type"] == "Constant" && shape.contains("value") &&
          shape["value"].is_number_integer())
        {
          return converter_.get_expr(
            create_list(shape["value"].get<int>(), fill_value));
        }
        throw std::runtime_error(
          "TypeError: numpy.full() shape must be an int or tuple/list of ints");
      }
      if (dims.size() == 1)
        return converter_.get_expr(create_list(dims[0], fill_value));
      if (dims.size() == 2)
      {
        nlohmann::json outer;
        outer["_type"] = "List";
        outer["elts"] = nlohmann::json::array();
        for (std::size_t i = 0; i < dims[0]; ++i)
          outer["elts"].push_back(create_list(dims[1], fill_value));
        return converter_.get_expr(outer);
      }
      throw std::runtime_error(
        "TypeError: numpy.full() currently supports up to 2D shapes");
    }

    if (function == "eye" || function == "identity")
    {
      reject_invalid_eye_identity_args(function);

      nlohmann::json n_node = call_["args"][0];
      resolve_var(n_node);
      nlohmann::json m_node = eye_column_arg_or_default(function, n_node);
      resolve_var(m_node);

      numeric_value n_value;
      if (!try_extract_numeric_constant(n_node, n_value))
        throw std::runtime_error(
          "TypeError: numpy.eye()/identity() requires constant integer sizes");

      numeric_value m_value;
      if (!try_extract_numeric_constant(m_node, m_value))
        throw std::runtime_error(
          "TypeError: numpy.eye() requires constant integer sizes");

      std::size_t n = static_cast<std::size_t>(n_value.int_value);
      std::size_t m = static_cast<std::size_t>(m_value.int_value);

      nlohmann::json out;
      out["_type"] = "List";
      out["elts"] = nlohmann::json::array();
      for (std::size_t i = 0; i < n; ++i)
      {
        nlohmann::json row;
        row["_type"] = "List";
        row["elts"] = nlohmann::json::array();
        for (std::size_t j = 0; j < m; ++j)
          row["elts"].push_back(
            {{"_type", "Constant"}, {"value", i == j ? 1 : 0}});
        out["elts"].push_back(row);
      }
      const bool old_build_static_lists = converter_.build_static_lists;
      converter_.build_static_lists = false;
      exprt expr = converter_.get_expr(out);
      converter_.build_static_lists = old_build_static_lists;
      return expr;
    }

    if (function == "linspace")
    {
      if (call_["args"].size() < 2 || call_["args"].size() > 3)
        throw std::runtime_error(
          "TypeError: numpy.linspace() expects 2 or 3 arguments");

      std::vector<numeric_value> values;
      values.reserve(call_["args"].size());
      for (auto arg : call_["args"])
      {
        resolve_var(arg);
        numeric_value value;
        if (!try_extract_numeric_constant(arg, value))
          throw std::runtime_error(
            "TypeError: numpy.linspace() currently supports constant numeric "
            "inputs only");
        values.push_back(value);
      }

      const double start = to_double(values[0]);
      const double stop = to_double(values[1]);
      const std::size_t num =
        values.size() == 3 ? static_cast<std::size_t>(values[2].int_value) : 50;
      if (num == 0)
        return converter_.get_expr(create_list(std::vector<double>{}));
      if (num == 1)
        return converter_.get_expr(create_list(std::vector<double>{start}));

      const double step = (stop - start) / static_cast<double>(num - 1);
      std::vector<double> samples;
      samples.reserve(num);
      for (std::size_t i = 0; i < num; ++i)
        samples.push_back(start + (step * static_cast<double>(i)));
      return converter_.get_expr(create_list(samples));
    }
  }

  // Unary operations
  if (call_["args"].size() == 1 || function_id_.get_function() == "norm")
  {
    const std::string &function = function_id_.get_function();
    static const std::set<std::string> matrix_functions = {
      "det", "inv", "eig", "eigvals", "svd"};
    if (matrix_functions.count(function) != 0)
      return linalg_unary(function, resolve_var);

    if (function == "norm")
      return linalg_norm([&resolve_var, this](nlohmann::json &arg) {
        resolve_var(arg);
        unwrap_linalg_operand(arg);
      });

    if (is_complex_function(function))
    {
      const auto &arg = call_["args"][0];
      scalar_value scalar;
      if (try_extract_scalar_constant(arg, scalar))
        return converter_.get_expr(
          to_json_constant(apply_complex_unary(function, scalar)));

      std::vector<scalar_value> values_1d;
      if (try_extract_scalar_1d_list(arg, values_1d))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &value : values_1d)
          out["elts"].push_back(
            to_json_constant(apply_complex_unary(function, value)));
        return converter_.get_expr(out);
      }

      std::vector<std::vector<scalar_value>> values_2d;
      if (try_extract_scalar_2d_list(arg, values_2d))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &row_values : values_2d)
        {
          nlohmann::json row;
          row["_type"] = "List";
          row["elts"] = nlohmann::json::array();
          for (const auto &value : row_values)
            row["elts"].push_back(
              to_json_constant(apply_complex_unary(function, value)));
          out["elts"].push_back(row);
        }
        return converter_.get_expr(out);
      }

      // Symbolic fallback for Name/Subscript/attribute paths.
      exprt arg_expr = converter_.get_expr(arg);
      const typet &dt = cached_double_type();
      if (is_complex_type(arg_expr.type()))
      {
        exprt real = complex_member(arg_expr, "real", dt);
        exprt imag = complex_member(arg_expr, "imag", dt);
        if (function == "real")
          return real;
        if (function == "imag")
          return imag;
        if (function == "conj" || function == "conjugate")
        {
          // V.3: build the conjugate's `0.0 - imag` negation in IREP2. migrate
          // lowers a legacy `minus` (id "-") to sub2t unconditionally (no
          // rounding mode, even for floatbv), so this sub2tc is the exact
          // round-trip of the legacy minus_exprt.
          expr2tc zero2, imag2;
          migrate_expr(from_double(0.0, dt), zero2);
          migrate_expr(imag, imag2);
          return make_complex(
            real, migrate_expr_back(sub2tc(migrate_type(dt), zero2, imag2)));
        }
        if (function == "abs")
          return converter_.get_complex_handler().handle_abs(arg_expr);
        if (function == "angle")
          return converter_.get_math_handler().handle_atan2(imag, real, call_);
      }
      else
      {
        if (function == "real")
          return arg_expr;
        if (function == "imag")
          return from_double(0.0, dt);
        if (function == "conj" || function == "conjugate")
          return arg_expr;
        if (function == "abs")
        {
          exprt real = arg_expr.type() == dt
                         ? arg_expr
                         : python_expr::build_plain_typecast(arg_expr, dt);
          return converter_.get_math_handler().handle_fabs(real, call_);
        }
        if (function == "angle")
        {
          exprt real = arg_expr.type() == dt
                         ? arg_expr
                         : python_expr::build_plain_typecast(arg_expr, dt);
          return converter_.get_math_handler().handle_atan2(
            from_double(0.0, dt), real, call_);
        }
      }
    }

    const auto &arg_type = call_["args"][0]["_type"];

    if (std::optional<exprt> value = try_numpy_math_constant())
      return *value;
    if (
      arg_type == "Constant" || arg_type == "UnaryOp" ||
      arg_type == "Subscript")
    {
      return function_call_expr::get();
    }
    else if (arg_type == "List")
    {
      const std::string &operation = function_id_.get_function();
      if (operation == "floor" || operation == "fabs" || operation == "trunc")
      {
        exprt folded = fold_numpy_unary_constant_list(
          converter_, operation, call_["args"][0]);
        if (converter_.current_lhs)
        {
          converter_.current_lhs->type() = folded.type();
          converter_.update_symbol(*converter_.current_lhs);
        }
        return folded;
      }

      if (operation == "arccos")
      {
        try
        {
          exprt folded = numpy_math_list(operation, call_["args"][0]);
          if (converter_.current_lhs)
          {
            converter_.current_lhs->type() = folded.type();
            converter_.update_symbol(*converter_.current_lhs);
          }
          return folded;
        }
        catch (const std::runtime_error &)
        {
        }

        const auto &list_arg = call_["args"][0];
        if (
          list_arg.contains("elts") && list_arg["elts"].is_array() &&
          !list_arg["elts"].empty() && list_arg["elts"][0].is_object() &&
          list_arg["elts"][0].contains("_type") &&
          list_arg["elts"][0]["_type"] == "List")
        {
          throw std::runtime_error(
            "Unsupported operation: numpy.arccos on runtime 2D arrays");
        }

        function_id_.set_function("__arccos_array");

        code_function_callt call =
          to_code_function_call(to_code(function_call_expr::get()));
        typet t = type_handler_.get_list_type(list_arg);

        converter_.current_lhs->type() = t;
        converter_.update_symbol(*converter_.current_lhs);

        call.arguments().push_back(np_address_of(*converter_.current_lhs));
        exprt array_size = from_integer(list_arg["elts"].size(), int_type());
        call.arguments().push_back(array_size);
        return call;
      }

      if (is_supported_numpy_unary_math(operation))
      {
        exprt folded = numpy_math_list(operation, call_["args"][0]);
        if (converter_.current_lhs)
        {
          converter_.current_lhs->type() = folded.type();
          converter_.update_symbol(*converter_.current_lhs);
        }
        return folded;
      }

      if (operation == "transpose")
      {
        const auto &list_arg = call_["args"][0];
        if (
          list_arg.contains("elts") && list_arg["elts"].is_array() &&
          (list_arg["elts"].empty() ||
           !(list_arg["elts"][0].is_object() &&
             list_arg["elts"][0].contains("_type") &&
             list_arg["elts"][0]["_type"] == "List")))
        {
          exprt folded = converter_.get_expr(list_arg);
          if (converter_.current_lhs)
          {
            converter_.current_lhs->type() = folded.type();
            converter_.update_symbol(*converter_.current_lhs);
          }
          return folded;
        }

        // Constant-fold transpose for fully constant 2D numeric lists.
        // This avoids forcing integer-only backend transpose for float
        // literals.
        if (
          allow_numpy_fold && list_arg.contains("elts") &&
          !list_arg["elts"].empty() && list_arg["elts"][0].is_object() &&
          list_arg["elts"][0].contains("_type") &&
          list_arg["elts"][0]["_type"] == "List")
        {
          const auto &rows = list_arg["elts"];
          const std::size_t row_count = rows.size();
          const std::size_t col_count =
            rows[0].contains("elts") ? rows[0]["elts"].size() : 0;
          bool is_rectangular = col_count > 0;

          for (const auto &row : rows)
          {
            if (
              !row.is_object() || !row.contains("_type") ||
              row["_type"] != "List" || !row.contains("elts") ||
              row["elts"].size() != col_count)
            {
              is_rectangular = false;
              break;
            }
          }

          if (is_rectangular)
          {
            nlohmann::json transposed;
            transposed["_type"] = "List";
            transposed["elts"] = nlohmann::json::array();

            bool all_numeric_constants = true;
            for (std::size_t c = 0; c < col_count && all_numeric_constants; ++c)
            {
              nlohmann::json out_row;
              out_row["_type"] = "List";
              out_row["elts"] = nlohmann::json::array();

              for (std::size_t r = 0; r < row_count; ++r)
              {
                numeric_value value;
                if (!try_extract_numeric_constant(rows[r]["elts"][c], value))
                {
                  all_numeric_constants = false;
                  break;
                }

                nlohmann::json elem;
                elem["_type"] = "Constant";
                elem["value"] = value.is_int
                                  ? nlohmann::json(value.int_value)
                                  : nlohmann::json(value.double_value);
                out_row["elts"].push_back(elem);
              }

              if (all_numeric_constants)
                transposed["elts"].push_back(out_row);
            }

            if (all_numeric_constants)
            {
              exprt folded = converter_.get_expr(transposed);
              if (converter_.current_lhs)
              {
                converter_.current_lhs->type() = folded.type();
                converter_.update_symbol(*converter_.current_lhs);
              }
              return folded;
            }
          }
        }

        code_function_callt call =
          to_code_function_call(to_code(function_call_expr::get()));
        typet t = call.arguments().at(0).type().subtype();
        converter_.current_lhs->type() = t;
        converter_.update_symbol(*converter_.current_lhs);
        call.arguments().push_back(np_address_of(*converter_.current_lhs));
        std::vector<int> shape = type_handler_.get_array_type_shape(t);
        call.arguments().push_back(from_integer(shape[0], int_type()));
        call.arguments().push_back(from_integer(shape[1], int_type()));
        return call;
      }
    }
    else if (arg_type == "Name")
    {
      auto arg = call_["args"][0];
      const std::string &function = function_id_.get_function();

      if (function == "transpose")
      {
        nlohmann::json decl = json_utils::find_var_decl(
          arg["id"], converter_.current_function_name(), converter_.ast());
        if (
          decl.contains("value") && decl["value"].is_object() &&
          is_dynamic_list_backed_numpy_constructor(decl["value"]))
        {
          std::optional<nlohmann::json> materialized =
            materialize_numpy_constructor_array(
              decl["value"], converter_.ast());
          if (!materialized)
            throw std::runtime_error(
              "TypeError: numpy.transpose() does not support this "
              "constructor call (unsupported keywords or non-constant "
              "arguments)");

          if (
            std::optional<exprt> folded =
              try_fold_transpose_literal_2d(*materialized, converter_))
          {
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = folded->type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return *folded;
          }

          return build_default_axis_transpose_expr(
            converter_.get_expr(*materialized),
            "TypeError: numpy.transpose currently supports fixed-shape arrays");
        }
      }

      resolve_var(arg);

      if (function == "transpose")
      {
        // The operand is not the assignment's bound value: converting it with
        // current_lhs set would let a view producer (e.g. a rank-3 subarray
        // resolved from the name) retype the target.
        exprt *saved_lhs = converter_.current_lhs;
        converter_.current_lhs = nullptr;
        exprt arg_expr = converter_.get_expr(arg);
        converter_.current_lhs = saved_lhs;
        if (
          std::optional<exprt> transposed =
            try_transpose_name_arg(arg, arg_expr))
          return *transposed;
      }

      nlohmann::json list_arg = unwrap_list_like_node(arg);

      // Handle calls with arrays as parameters; e.g. np.ceil([1, 2, 3])
      if (!list_arg.is_null() && list_arg.is_object())
      {
        if (function == "arccos")
        {
          try
          {
            if (allow_numpy_fold)
            {
              exprt folded = numpy_math_list(function, list_arg);
              if (converter_.current_lhs)
              {
                converter_.current_lhs->type() = folded.type();
                converter_.update_symbol(*converter_.current_lhs);
              }
              return folded;
            }
          }
          catch (const std::runtime_error &)
          {
          }

          if (
            list_arg.contains("elts") && list_arg["elts"].is_array() &&
            !list_arg["elts"].empty() && list_arg["elts"][0].is_object() &&
            list_arg["elts"][0].contains("_type") &&
            list_arg["elts"][0]["_type"] == "List")
          {
            throw std::runtime_error(
              "Unsupported operation: numpy.arccos on runtime 2D arrays");
          }

          function_id_.set_function("__arccos_array");

          code_function_callt call =
            to_code_function_call(to_code(function_call_expr::get()));
          typet t = type_handler_.get_list_type(list_arg);
          if (!converter_.current_lhs)
            throw std::runtime_error(
              "Internal error: numpy.arccos runtime lowering requires an "
              "assignment target");
          auto &current_lhs = *converter_.current_lhs;
          current_lhs.type() = t;
          converter_.update_symbol(current_lhs);

          call.arguments().push_back(np_address_of(current_lhs));
          exprt array_size = from_integer(list_arg["elts"].size(), int_type());
          call.arguments().push_back(array_size);
          return call;
        }

        if (function == "transpose")
        {
          typet t = type_handler_.get_list_type(list_arg);
          if (allow_numpy_fold && !t.subtype().is_array())
          {
            exprt folded = converter_.get_expr(list_arg);
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = folded.type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return folded;
          }

          std::vector<int> shape = type_handler_.get_array_type_shape(t);
          if (shape.size() != 2)
          {
            return build_default_axis_transpose_expr(
              converter_.get_expr(list_arg),
              "TypeError: numpy.transpose currently supports fixed-shape "
              "arrays");
          }

          typet base_type = t.subtype().subtype();
          const bool is_float = is_floatbv_type(scalar_probe_type(base_type));

          function_id_.set_function(
            is_float ? "transpose_double" : "transpose");

          code_function_callt call =
            to_code_function_call(to_code(function_call_expr::get()));

          typet result_row_type =
            type_handler_.build_array(base_type, shape[0]);
          typet result_type =
            type_handler_.build_array(result_row_type, shape[1]);
          if (!converter_.current_lhs)
            throw std::runtime_error(
              "Internal error: numpy.transpose runtime lowering requires an "
              "assignment target");
          auto &current_lhs = *converter_.current_lhs;
          current_lhs.type() = result_type;
          converter_.update_symbol(current_lhs);

          auto &args = call.arguments();
          typet flat_ptr_type =
            pointer_typet(is_float ? base_type : long_long_int_type());
          if (!args.empty())
            args[0] = python_expr::build_plain_typecast(args[0], flat_ptr_type);

          exprt row0 = np_index(
            current_lhs, from_integer(0, size_type()), result_type.subtype());
          exprt elem00 =
            np_index(row0, from_integer(0, size_type()), base_type);
          args.push_back(
            python_expr::build_plain_typecast(
              np_address_of(elem00), flat_ptr_type));
          args.push_back(from_integer(shape[0], int_type()));
          args.push_back(from_integer(shape[1], int_type()));
          return call;
        }

        if (is_supported_numpy_unary_math(function))
        {
          if (allow_numpy_fold)
          {
            exprt folded = numpy_math_list(function, list_arg);
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = folded.type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return folded;
          }
        }

        // Constant-fold np.ceil for concrete 1D numeric lists.
        if (function == "ceil")
        {
          std::vector<numeric_value> input_values;
          if (
            allow_numpy_fold &&
            try_extract_numeric_1d_list(list_arg, input_values))
          {
            nlohmann::json out;
            out["_type"] = "List";
            out["elts"] = nlohmann::json::array();

            for (const auto &value : input_values)
            {
              nlohmann::json elem;
              elem["_type"] = "Constant";
              elem["value"] = std::ceil(to_double(value));
              out["elts"].push_back(elem);
            }
            exprt folded = converter_.get_expr(out);
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = folded.type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return folded;
          }
        }

        // Append array postfix to call array variants, e.g., ceil_array instead
        // of ceil
        std::string func_name = function_id_.get_function();
        if (func_name == "ceil")
          func_name = "__" + func_name + "_array";
        function_id_.set_function(func_name);

        code_function_callt call =
          to_code_function_call(to_code(function_call_expr::get()));
        typet t = type_handler_.get_list_type(list_arg);
        if (!converter_.current_lhs)
          throw std::runtime_error(
            "Internal error: numpy.ceil runtime lowering requires an "
            "assignment target");
        auto &current_lhs = *converter_.current_lhs;

        // In a call like result = np.ceil(v), the type of 'result' is only
        // known after processing the argument 'v'. At this point, we have the
        // argument's type information, so we update the type of the LHS
        // expression accordingly.

        if (t.subtype().is_array())
          current_lhs.type() = long_long_int_type();
        else
          current_lhs.type() = t;

        converter_.update_symbol(current_lhs);

        // NumPy math functions on arrays are translated to C-style calls with
        // the signature: func(input, output, size). For example, result =
        // np.ceil(v) becomes ceil_array(v, result, sizeof(v)). The lines below
        // add the output array and size arguments to the call.

        // Add output argument
        call.arguments().push_back(np_address_of(current_lhs));

        // Add array size arguments
        if (t.subtype().is_array())
        {
          std::vector<int> shape = type_handler_.get_array_type_shape(t);
          call.arguments().push_back(from_integer(shape[0], int_type()));
          call.arguments().push_back(from_integer(shape[1], int_type()));
        }
        else
        {
          exprt array_size = from_integer(arg["elts"].size(), int_type());
          call.arguments().push_back(array_size);
        }

        return call;
      }
    }
  }

  // Binary operations
  if (call_["args"].size() == 2)
  {
    const std::string &function = function_id_.get_function();
    auto lhs = call_["args"][0];
    auto rhs = call_["args"][1];
    auto original_lhs = lhs;
    auto original_rhs = rhs;

    resolve_var(lhs);
    resolve_var(rhs);

    if (function == "solve")
      return linalg_solve_call(original_lhs, original_rhs, lhs, rhs);

    if (should_fallback_to_numpy_model(function))
      return function_call_expr::get();

    if (
      function == "power" && lhs.contains("value") && rhs.contains("value") &&
      lhs["value"].is_number_integer() && rhs["value"].is_number_integer() &&
      rhs["value"].get<int64_t>() < 0)
    {
      throw_negative_integer_power_error();
    }

    if (
      allow_numpy_fold &&
      (function == "add" || function == "subtract" || function == "multiply" ||
       function == "divide" || function == "power"))
    {
      if (
        lhs["_type"] == "List" && rhs["_type"] == "List" &&
        lhs.contains("elts") && rhs.contains("elts") &&
        lhs["elts"].is_array() && rhs["elts"].is_array() &&
        lhs["elts"].empty() && rhs["elts"].empty())
      {
        throw std::runtime_error(
          "TypeError: numpy operation on two empty arrays is not supported "
          "yet");
      }

      std::vector<std::size_t> lhs_shape;
      std::vector<std::size_t> rhs_shape;

      scalar_value lhs_scalar;
      scalar_value rhs_scalar;
      if (
        try_extract_scalar_constant(lhs, lhs_scalar) &&
        try_extract_scalar_constant(rhs, rhs_scalar))
      {
        if (lhs_scalar.is_complex || rhs_scalar.is_complex)
        {
          return converter_.get_expr(to_json_constant(
            apply_complex_binary(function, lhs_scalar, rhs_scalar)));
        }
      }

      std::vector<scalar_value> lhs_1d;
      std::vector<scalar_value> rhs_1d;
      if (
        try_extract_scalar_1d_list(lhs, lhs_1d) &&
        try_extract_scalar_1d_list(rhs, rhs_1d))
      {
        if (has_complex(lhs_1d) || has_complex(rhs_1d))
        {
          if (lhs_1d.size() != rhs_1d.size())
            throw std::runtime_error(
              "operands could not be broadcast together");
          nlohmann::json out;
          out["_type"] = "List";
          out["elts"] = nlohmann::json::array();
          for (std::size_t i = 0; i < lhs_1d.size(); ++i)
          {
            out["elts"].push_back(to_json_constant(
              apply_complex_binary(function, lhs_1d[i], rhs_1d[i])));
          }
          return converter_.get_expr(out);
        }
      }

      std::vector<std::vector<scalar_value>> lhs_2d;
      std::vector<std::vector<scalar_value>> rhs_2d;
      if (
        try_extract_scalar_2d_list(lhs, lhs_2d) &&
        try_extract_scalar_2d_list(rhs, rhs_2d))
      {
        if (has_complex(lhs_2d) || has_complex(rhs_2d))
        {
          if (lhs_2d.size() != rhs_2d.size())
            throw std::runtime_error(
              "operands could not be broadcast together");
          nlohmann::json out;
          out["_type"] = "List";
          out["elts"] = nlohmann::json::array();
          for (std::size_t r = 0; r < lhs_2d.size(); ++r)
          {
            if (lhs_2d[r].size() != rhs_2d[r].size())
              throw std::runtime_error(
                "operands could not be broadcast together");
            nlohmann::json row;
            row["_type"] = "List";
            row["elts"] = nlohmann::json::array();
            for (std::size_t c = 0; c < lhs_2d[r].size(); ++c)
            {
              row["elts"].push_back(to_json_constant(
                apply_complex_binary(function, lhs_2d[r][c], rhs_2d[r][c])));
            }
            out["elts"].push_back(row);
          }
          return converter_.get_expr(out);
        }
      }

      if (
        try_extract_scalar_1d_list(lhs, lhs_1d) &&
        try_extract_scalar_constant(rhs, rhs_scalar) &&
        (has_complex(lhs_1d) || rhs_scalar.is_complex))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &v : lhs_1d)
          out["elts"].push_back(
            to_json_constant(apply_complex_binary(function, v, rhs_scalar)));
        return converter_.get_expr(out);
      }
      if (
        try_extract_scalar_constant(lhs, lhs_scalar) &&
        try_extract_scalar_1d_list(rhs, rhs_1d) &&
        (lhs_scalar.is_complex || has_complex(rhs_1d)))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &v : rhs_1d)
          out["elts"].push_back(
            to_json_constant(apply_complex_binary(function, lhs_scalar, v)));
        return converter_.get_expr(out);
      }
      if (
        try_extract_scalar_2d_list(lhs, lhs_2d) &&
        try_extract_scalar_constant(rhs, rhs_scalar) &&
        (has_complex(lhs_2d) || rhs_scalar.is_complex))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &row_vals : lhs_2d)
        {
          nlohmann::json row;
          row["_type"] = "List";
          row["elts"] = nlohmann::json::array();
          for (const auto &v : row_vals)
            row["elts"].push_back(
              to_json_constant(apply_complex_binary(function, v, rhs_scalar)));
          out["elts"].push_back(row);
        }
        return converter_.get_expr(out);
      }
      if (
        try_extract_scalar_constant(lhs, lhs_scalar) &&
        try_extract_scalar_2d_list(rhs, rhs_2d) &&
        (lhs_scalar.is_complex || has_complex(rhs_2d)))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &row_vals : rhs_2d)
        {
          nlohmann::json row;
          row["_type"] = "List";
          row["elts"] = nlohmann::json::array();
          for (const auto &v : row_vals)
            row["elts"].push_back(
              to_json_constant(apply_complex_binary(function, lhs_scalar, v)));
          out["elts"].push_back(row);
        }
        return converter_.get_expr(out);
      }
      if (
        try_extract_scalar_1d_list(lhs, lhs_1d) &&
        try_extract_scalar_constant(rhs, rhs_scalar))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &v : lhs_1d)
          out["elts"].push_back(
            to_json_constant(apply_complex_binary(function, v, rhs_scalar)));
        exprt folded = converter_.get_expr(out);
        if (converter_.current_lhs)
        {
          converter_.current_lhs->type() = folded.type();
          converter_.update_symbol(*converter_.current_lhs);
        }
        return folded;
      }
      if (
        try_extract_scalar_constant(lhs, lhs_scalar) &&
        try_extract_scalar_1d_list(rhs, rhs_1d))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &v : rhs_1d)
          out["elts"].push_back(
            to_json_constant(apply_complex_binary(function, lhs_scalar, v)));
        exprt folded = converter_.get_expr(out);
        if (converter_.current_lhs)
        {
          converter_.current_lhs->type() = folded.type();
          converter_.update_symbol(*converter_.current_lhs);
        }
        return folded;
      }
      if (
        try_extract_scalar_2d_list(lhs, lhs_2d) &&
        try_extract_scalar_constant(rhs, rhs_scalar))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &row_vals : lhs_2d)
        {
          nlohmann::json row;
          row["_type"] = "List";
          row["elts"] = nlohmann::json::array();
          for (const auto &v : row_vals)
            row["elts"].push_back(
              to_json_constant(apply_complex_binary(function, v, rhs_scalar)));
          out["elts"].push_back(row);
        }
        exprt folded = converter_.get_expr(out);
        if (converter_.current_lhs)
        {
          converter_.current_lhs->type() = folded.type();
          converter_.update_symbol(*converter_.current_lhs);
        }
        return folded;
      }
      if (
        try_extract_scalar_constant(lhs, lhs_scalar) &&
        try_extract_scalar_2d_list(rhs, rhs_2d))
      {
        nlohmann::json out;
        out["_type"] = "List";
        out["elts"] = nlohmann::json::array();
        for (const auto &row_vals : rhs_2d)
        {
          nlohmann::json row;
          row["_type"] = "List";
          row["elts"] = nlohmann::json::array();
          for (const auto &v : row_vals)
            row["elts"].push_back(
              to_json_constant(apply_complex_binary(function, lhs_scalar, v)));
          out["elts"].push_back(row);
        }
        exprt folded = converter_.get_expr(out);
        if (converter_.current_lhs)
        {
          converter_.current_lhs->type() = folded.type();
          converter_.update_symbol(*converter_.current_lhs);
        }
        return folded;
      }
      if (
        get_literal_shape(lhs, lhs_shape) && get_literal_shape(rhs, rhs_shape))
      {
        std::vector<std::size_t> result_shape;
        if (
          compute_broadcast_shape(lhs_shape, rhs_shape, result_shape) &&
          result_shape.size() <= 2)
        {
          nlohmann::json folded;
          std::vector<std::size_t> indices;
          if (
            build_broadcast_literal_result(
              function,
              lhs,
              lhs_shape,
              rhs,
              rhs_shape,
              result_shape,
              indices,
              0,
              folded))
          {
            exprt result_expr = converter_.get_expr(folded);
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = result_expr.type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return result_expr;
          }
        }
      }
    }

    if (
      (lhs["_type"] == "Constant" || lhs["_type"] == "UnaryOp") &&
      (rhs["_type"] == "Constant" || rhs["_type"] == "UnaryOp"))
    {
      bool lhs_is_float =
        (lhs["_type"] == "UnaryOp" ? lhs["operand"]["value"].is_number_float()
                                   : lhs["value"].is_number_float());
      bool rhs_is_float =
        (rhs["_type"] == "UnaryOp" ? rhs["operand"]["value"].is_number_float()
                                   : rhs["value"].is_number_float());

      if (lhs_is_float || rhs_is_float)
      {
        double lhs_val = get_constant_value<double>(lhs);
        double rhs_val = get_constant_value<double>(rhs);
        expr = create_binary_op(
          function_id_.get_function(), kConstant, lhs_val, rhs_val);
      }
      else
      {
        int lhs_val = get_constant_value<int>(lhs);
        int rhs_val = get_constant_value<int>(rhs);
        expr = create_binary_op(
          function_id_.get_function(), kConstant, lhs_val, rhs_val);
      }
    }
    else if (lhs["_type"] == "AnnAssign" && rhs["_type"] == "AnnAssign")
    {
      expr = create_binary_op(
        function_id_.get_function(),
        kName,
        lhs["target"]["id"],
        rhs["target"]["id"]);
    }
    else if (lhs["_type"] == "List" && rhs["_type"] == "List")
    {
      // Get the name of the function being called (e.g., "dot" or "matmul")
      const std::string &operation = function_id_.get_function();

      if (operation == "dot" || operation == "matmul")
      {
        if (
          lhs.contains("elts") && rhs.contains("elts") &&
          lhs["elts"].is_array() && rhs["elts"].is_array() &&
          (lhs["elts"].empty() || rhs["elts"].empty()))
        {
          throw std::runtime_error(
            "TypeError: numpy.dot does not support empty operands");
        }

        if (
          operation == "dot" &&
          (literal_list_contains_bool(lhs) || literal_list_contains_bool(rhs)))
        {
          nlohmann::json folded;
          if (fold_literal_dot(lhs, rhs, folded))
          {
            exprt folded_expr = converter_.get_expr(folded);
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = folded_expr.type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return folded_expr;
          }
        }

        // The runtime backend call below writes its result through the
        // address of current_lhs; a bare expression statement (result
        // discarded, e.g. `np.dot(a, b)` with no assignment) has no
        // current_lhs and previously crashed dereferencing a null pointer
        // instead of producing this diagnostic (matches the existing
        // arccos/transpose/ceil convention for the same requirement).
        if (!converter_.current_lhs)
          throw std::runtime_error(
            "Internal error: numpy." + operation +
            " runtime lowering requires an assignment target");

        // Determine dimensionality of both operands
        bool lhs_is_2d = type_handler_.is_2d_array(lhs);
        bool rhs_is_2d = type_handler_.is_2d_array(rhs);

        size_t m, n, n2, p;
        typet base_type;
        bool result_is_scalar = false;
        bool result_is_1d = false;

        if (!lhs_is_2d && !rhs_is_2d)
        {
          // 1D × 1D case: vector dot product
          size_t lhs_len = lhs["elts"].size();
          size_t rhs_len = rhs["elts"].size();

          if (lhs_len != rhs_len)
          {
            throw std::runtime_error("Incompatible shapes for dot product");
          }

          // Get element type from the first element node itself. Passing the
          // node (not a presumed ["value"] subfield) lets get_typet resolve a
          // symbolic Name element (e.g. a = nondet_int()) to its real type;
          // ["value"] is absent on a Name node and yielded a void element type,
          // which made the flat int64 buffer access overflow (#5115).
          base_type = type_handler_.get_typet(lhs["elts"][0]);

          // For 1D dot product, treat as (1×n) × (n×1) = (1×1) scalar
          m = 1;
          n = lhs_len;
          n2 = rhs_len;
          p = 1;

          // Result is a scalar, not a matrix
          converter_.current_lhs->type() = base_type;
          result_is_scalar = true;
        }
        else if (!lhs_is_2d && rhs_is_2d)
        {
          // 1D × 2D case: (n,) × (n, p) -> (p,)
          size_t lhs_len = lhs["elts"].size();
          size_t rhs_rows = rhs["elts"].size();
          size_t rhs_cols = rhs["elts"][0]["elts"].size();

          if (lhs_len != rhs_rows)
          {
            throw std::runtime_error("Incompatible shapes for dot product");
          }

          // See #5115: pass the element node so symbolic elements resolve.
          base_type = type_handler_.get_typet(rhs["elts"][0]["elts"][0]);

          m = 1;
          n = lhs_len;
          n2 = rhs_rows;
          p = rhs_cols;

          // Result is 1D array of length p
          typet result_type = type_handler_.build_array(base_type, p);
          converter_.current_lhs->type() = result_type;
          result_is_1d = true;
        }
        else if (lhs_is_2d && !rhs_is_2d)
        {
          // 2D × 1D case: (m, n) × (n,) -> (m,)
          size_t lhs_rows = lhs["elts"].size();
          size_t lhs_cols = lhs["elts"][0]["elts"].size();
          size_t rhs_len = rhs["elts"].size();

          if (lhs_cols != rhs_len)
          {
            throw std::runtime_error("Incompatible shapes for dot product");
          }

          // See #5115: pass the element node so symbolic elements resolve.
          base_type = type_handler_.get_typet(lhs["elts"][0]["elts"][0]);

          m = lhs_rows;
          n = lhs_cols;
          n2 = rhs_len;
          p = 1;

          // Result is 1D array of length m
          typet result_type = type_handler_.build_array(base_type, m);
          converter_.current_lhs->type() = result_type;
          result_is_1d = true;
        }
        else
        {
          // 2D × 2D case: original matrix multiplication logic
          m = lhs["elts"].size();
          n = lhs["elts"][0]["elts"].size();
          n2 = rhs["elts"].size();
          p = rhs["elts"][0]["elts"].size();

          if (n != n2)
          {
            throw std::runtime_error("Incompatible shapes for dot product");
          }

          // See #5115: pass the element node so symbolic elements resolve.
          base_type = type_handler_.get_typet(lhs["elts"][0]["elts"][0]);

          // [[...]] access pattern (A[i][j]). The backend dot() accesses the
          // result via a flat int64_t* pointer obtained by taking the address
          // of the first element (A[0][0]).
          typet row_type = type_handler_.build_array(base_type, p);
          typet result_type = type_handler_.build_array(row_type, m);
          if (converter_.current_lhs != nullptr)
            converter_.current_lhs->type() = result_type;
        }

        // Select the backend by element type: integer matrices use dot(), which
        // accumulates into int64_t; floating-point matrices must use
        // dot_double(), which accumulates into double. Using the integer dot()
        // on double data reinterprets the float bit pattern as int64 and is
        // unsound (#5115). "matmul" is normalised to the matching backend.
        // Scoped to the default floatbv encoding; the non-default --fixedbv
        // float path is left as-is (a separate, pre-existing concern).
        const type2tc base_kind = scalar_probe_type(base_type);
        const bool is_float = is_floatbv_type(base_kind);
        const unsigned dtype_bits =
          is_bv_type(base_kind) ? base_kind->get_width() : 64;
        function_id_.set_function(is_float ? "dot_double" : "dot");
        // Update the symbol associated with the result
        if (converter_.current_lhs != nullptr)
          converter_.update_symbol(*converter_.current_lhs);

        // Generate a function call expression to the selected backend function
        code_function_callt call =
          to_code_function_call(to_code(function_call_expr::get()));

        // The first two arguments are pointers to the input arrays.
        // function_call_expr::get() produces pointer-to-array-of-array
        // (e.g. int (*)[1][1]); the backend expects a flat element pointer
        // (int64_t* for dot(), double* for dot_double()). Cast both inputs to
        // the flat element pointer so the pointer arithmetic strides correctly.
        typet flat_ptr_type =
          pointer_typet(is_float ? base_type : long_long_int_type());
        auto &args = call.arguments();
        if (args.size() >= 2)
        {
          args[0] = python_expr::build_plain_typecast(args[0], flat_ptr_type);
          args[1] = python_expr::build_plain_typecast(args[1], flat_ptr_type);
        }

        // Arguments:
        // 3. Output pointer (result): scalar/vector cases can use the symbol
        //    address directly; matrix results need the address of [0][0] so the
        //    flat pointer arithmetic in dot() lands on the first scalar.
        // 4-6. Dimensions (int64_t): m, n, p
        exprt result_ptr;
        if (result_is_scalar || result_is_1d)
        {
          result_ptr = np_address_of(*converter_.current_lhs);
        }
        else
        {
          exprt row0 = np_index(
            *converter_.current_lhs,
            from_integer(0, size_type()),
            converter_.current_lhs->type().subtype());
          exprt elem00 =
            np_index(row0, from_integer(0, size_type()), base_type);
          result_ptr = np_address_of(elem00);
        }
        args.push_back(
          python_expr::build_plain_typecast(result_ptr, flat_ptr_type));
        args.push_back(from_integer(m, long_long_int_type()));
        args.push_back(from_integer(n, long_long_int_type()));
        args.push_back(from_integer(p, long_long_int_type()));
        if (!is_float)
          args.push_back(from_integer(dtype_bits, long_long_int_type()));

        return call;
      }
      // Handle other binary operations like add, subtract, multiply, divide
      if (
        operation == "add" || operation == "subtract" ||
        operation == "multiply" || operation == "divide")
      {
        // Empty-list x empty-list currently has no stable umath lowering in
        // this frontend path; reject explicitly instead of allowing internal
        // backend failures.
        if (
          lhs.contains("elts") && rhs.contains("elts") &&
          lhs["elts"].is_array() && rhs["elts"].is_array() &&
          lhs["elts"].empty() && rhs["elts"].empty())
        {
          throw std::runtime_error(
            "TypeError: numpy operation on two empty arrays is not supported "
            "yet");
        }

        std::vector<std::size_t> lhs_shape;
        std::vector<std::size_t> rhs_shape;

        if (
          !get_literal_shape(lhs, lhs_shape) ||
          !get_literal_shape(rhs, rhs_shape))
        {
          throw std::runtime_error(
            "TypeError: numpy elementwise operations require literal arrays "
            "in this path");
        }

        std::vector<std::size_t> result_shape;
        if (!compute_broadcast_shape(lhs_shape, rhs_shape, result_shape))
        {
          throw std::runtime_error(
            "operands could not be broadcast together with shapes " +
            format_shape(lhs_shape) + " " + format_shape(rhs_shape));
        }

        if (result_shape.size() > 2)
        {
          throw std::runtime_error(
            "TypeError: numpy elementwise operations currently support up to "
            "2D arrays");
        }

        auto as_dim =
          [](const std::vector<std::size_t> &shape, std::size_t axis) {
            if (shape.empty())
              return from_integer(1, int_type());
            if (shape.size() == 1)
              return from_integer(
                axis == 0 ? 1 : static_cast<int>(shape[0]), int_type());
            return from_integer(
              static_cast<int>(axis < shape.size() ? shape[axis] : 1),
              int_type());
          };

        auto build_array_type =
          [&](const std::vector<std::size_t> &shape, const typet &elem_type) {
            if (shape.empty())
              return elem_type;

            typet array_type = elem_type;
            for (auto it = shape.rbegin(); it != shape.rend(); ++it)
              array_type = type_handler_.build_array(array_type, *it);
            return array_type;
          };

        const type2tc lhs_scalar_type = scalar_probe_type(
          type_utils::array_scalar_type(type_handler_.get_typet(lhs)));
        const type2tc rhs_scalar_type = scalar_probe_type(
          type_utils::array_scalar_type(type_handler_.get_typet(rhs)));
        const bool is_float =
          is_floatbv_type(lhs_scalar_type) || is_floatbv_type(rhs_scalar_type);

        typet elem_type =
          is_float ? double_type()
          : is_bool_type(lhs_scalar_type) || is_bool_type(rhs_scalar_type)
            ? bool_type()
            : int_type();
        typet t = build_array_type(result_shape, elem_type);
        function_id_.set_function(operation + (is_float ? "_double" : ""));

        converter_.current_lhs->type() = t;
        converter_.update_symbol(*converter_.current_lhs);

        code_function_callt call =
          to_code_function_call(to_code(function_call_expr::get()));
        auto &args = call.arguments();
        const typet flat_ptr_type =
          pointer_typet(is_float ? double_type() : long_long_int_type());
        if (args.size() >= 2)
        {
          // V.3: build the flat-pointer arg casts in IREP2 via
          // build_plain_typecast, matching the sibling binary-op branches (e.g.
          // lines 3133-3134).
          args[0] = python_expr::build_plain_typecast(args[0], flat_ptr_type);
          args[1] = python_expr::build_plain_typecast(args[1], flat_ptr_type);
        }
        args.push_back(
          python_expr::build_plain_typecast(
            np_address_of(*converter_.current_lhs), flat_ptr_type));
        args.push_back(as_dim(lhs_shape, 0));
        args.push_back(as_dim(lhs_shape, 1));
        args.push_back(as_dim(rhs_shape, 0));
        args.push_back(as_dim(rhs_shape, 1));

        return call;
      }

      if (should_fallback_to_numpy_model(operation))
        return function_call_expr::get();

      throw std::runtime_error("Unsupported operation: " + operation);
    }
    else if (function == "dot" || function == "matmul")
    {
      if (!converter_.current_lhs)
        throw std::runtime_error("Unsupported Numpy call: " + function);

      exprt lhs_arg = converter_.get_expr(original_lhs);
      exprt rhs_arg = converter_.get_expr(original_rhs);
      std::vector<int> lhs_shape =
        type_handler_.get_array_type_shape(lhs_arg.type());
      std::vector<int> rhs_shape =
        type_handler_.get_array_type_shape(rhs_arg.type());

      if (
        lhs_shape.empty() || rhs_shape.empty() || lhs_shape.size() > 2 ||
        rhs_shape.size() > 2)
      {
        throw std::runtime_error("Unsupported Numpy call: " + function);
      }

      if (lhs_shape[0] == 0 || rhs_shape[0] == 0)
        throw std::runtime_error(
          "TypeError: numpy.dot does not support empty operands");

      bool result_is_scalar = false;
      bool result_is_1d = false;
      std::size_t m = 0;
      std::size_t n = 0;
      std::size_t p = 0;

      if (lhs_shape.size() == 1 && rhs_shape.size() == 1)
      {
        if (lhs_shape[0] != rhs_shape[0])
          throw std::runtime_error("Incompatible shapes for dot product");
        m = 1;
        n = static_cast<std::size_t>(lhs_shape[0]);
        p = 1;
        converter_.current_lhs->type() =
          type_utils::array_scalar_type(lhs_arg.type());
        result_is_scalar = true;
      }
      else if (lhs_shape.size() == 1 && rhs_shape.size() == 2)
      {
        if (lhs_shape[0] != rhs_shape[0])
          throw std::runtime_error("Incompatible shapes for dot product");
        m = 1;
        n = static_cast<std::size_t>(lhs_shape[0]);
        p = static_cast<std::size_t>(rhs_shape[1]);
        typet base_type = type_utils::array_scalar_type(rhs_arg.type());
        converter_.current_lhs->type() =
          type_handler_.build_array(base_type, p);
        result_is_1d = true;
      }
      else if (lhs_shape.size() == 2 && rhs_shape.size() == 1)
      {
        if (lhs_shape[1] != rhs_shape[0])
          throw std::runtime_error("Incompatible shapes for dot product");
        m = static_cast<std::size_t>(lhs_shape[0]);
        n = static_cast<std::size_t>(lhs_shape[1]);
        p = 1;
        typet base_type = type_utils::array_scalar_type(lhs_arg.type());
        converter_.current_lhs->type() =
          type_handler_.build_array(base_type, m);
        result_is_1d = true;
      }
      else
      {
        if (lhs_shape[1] != rhs_shape[0])
          throw std::runtime_error("Incompatible shapes for dot product");
        m = static_cast<std::size_t>(lhs_shape[0]);
        n = static_cast<std::size_t>(lhs_shape[1]);
        p = static_cast<std::size_t>(rhs_shape[1]);
        typet base_type = type_utils::array_scalar_type(lhs_arg.type());
        typet row_type = type_handler_.build_array(base_type, p);
        converter_.current_lhs->type() = type_handler_.build_array(row_type, m);
      }

      typet base_type = type_utils::array_scalar_type(lhs_arg.type());
      const type2tc base_kind = scalar_probe_type(base_type);
      const bool is_float = is_floatbv_type(base_kind);
      const unsigned dtype_bits =
        is_bv_type(base_kind) ? base_kind->get_width() : 64;
      function_id_.set_function(is_float ? "dot_double" : "dot");
      converter_.update_symbol(*converter_.current_lhs);

      code_function_callt call =
        to_code_function_call(to_code(function_call_expr::get()));
      typet flat_ptr_type =
        pointer_typet(is_float ? base_type : long_long_int_type());
      auto &args = call.arguments();
      if (args.size() >= 2)
      {
        args[0] = python_expr::build_plain_typecast(args[0], flat_ptr_type);
        args[1] = python_expr::build_plain_typecast(args[1], flat_ptr_type);
      }

      exprt result_ptr;
      if (result_is_scalar || result_is_1d)
      {
        result_ptr = np_address_of(*converter_.current_lhs);
      }
      else
      {
        exprt row0 = np_index(
          *converter_.current_lhs,
          from_integer(0, size_type()),
          converter_.current_lhs->type().subtype());
        exprt elem00 = np_index(row0, from_integer(0, size_type()), base_type);
        result_ptr = np_address_of(elem00);
      }
      args.push_back(
        python_expr::build_plain_typecast(result_ptr, flat_ptr_type));
      args.push_back(from_integer(m, long_long_int_type()));
      args.push_back(from_integer(n, long_long_int_type()));
      args.push_back(from_integer(p, long_long_int_type()));
      if (!is_float)
        args.push_back(from_integer(dtype_bits, long_long_int_type()));

      return call;
    }
  }

  if (expr.empty())
  {
    if (should_fallback_to_numpy_model(function_id_.get_function()))
      return function_call_expr::get();
    throw std::runtime_error(
      "Unsupported Numpy call: " + function_id_.get_function());
  }

  return converter_.get_expr(expr);
}

// A Name argument materialize_arange() cannot see through directly (e.g. the
// `n` in `n = 3; np.arange(n)`) is resolved to its declaration's value here,
// mirroring what the operational-model fallback used to do by plain
// interpretation. Only a single-level lookup is attempted; anything that
// does not resolve to a value (a genuinely non-constant parameter, a nondet
// value, a further Name chain) is left untouched and correctly declines in
// materialize_arange() afterwards.
static nlohmann::json resolve_arange_call_args(
  const nlohmann::json &args,
  const std::string &function,
  const nlohmann::json &ast)
{
  nlohmann::json resolved = args;
  for (auto &arg : resolved)
  {
    if (!arg.is_object() || arg.value("_type", std::string()) != "Name")
      continue;
    const nlohmann::json decl =
      json_utils::find_var_decl(arg["id"].get<std::string>(), function, ast);
    if (decl.contains("value") && decl["value"].is_object())
      arg = decl["value"];
  }
  return resolved;
}

std::optional<nlohmann::json> numpy_call_expr::arange_literal(
  const nlohmann::json &call,
  const std::string &function,
  const nlohmann::json &ast)
{
  return materialize_arange_dtype(
    resolve_arange_call_args(call["args"], function, ast),
    constructor_dtype_name(call, ast));
}

// Whether the literal list `np.arange` or `np.linspace` produced is bound
// to a name as a static array: it must be non-empty and the call must take
// no keyword, which the list form handles.
// Whether the literal list a constructor produced is bound to a name as a
// static array: it must be non-empty and every keyword must be one the
// literal already reflects; any other keyword keeps the list form, which
// handles it or reports it.
bool numpy_call_expr::binds_static_array(const nlohmann::json &list) const
{
  const std::string function = function_id_.get_function();
  static const std::map<std::string, std::set<std::string>> keywords = {
    {"arange", {"dtype"}},
    {"linspace", {"dtype", "endpoint", "retstep"}},
    {"full", {"dtype"}},
    {"identity", {"dtype"}},
    {"eye", {"dtype", "M", "k"}}};
  const auto allowed = keywords.find(function);
  if (allowed == keywords.end())
    return false;
  for (const auto &kw : call_.value("keywords", nlohmann::json::array()))
    if (allowed->second.count(kw.value("arg", "")) == 0)
      return false;
  return converter_.current_lhs != nullptr &&
         converter_.current_lhs->is_symbol() && list.contains("elts") &&
         !list["elts"].empty();
}

// The literal rows of `np.eye`/`np.identity`. Bound to a name it is an
// ndarray of NumPy's default float64; in place it stays the integer list a
// list literal compares with.
nlohmann::json numpy_call_expr::eye_literal(
  const std::string &function,
  std::size_t rows,
  std::size_t cols) const
{
  const long long k = eye_diagonal_offset(function);
  const bool floats = binds_static_array(
    nlohmann::json{{"elts", nlohmann::json::array({nlohmann::json()})}});
  nlohmann::json out = {{"_type", "List"}, {"elts", nlohmann::json::array()}};
  for (std::size_t i = 0; i < rows; ++i)
  {
    nlohmann::json row = {{"_type", "List"}, {"elts", nlohmann::json::array()}};
    for (std::size_t j = 0; j < cols; ++j)
    {
      const bool one =
        static_cast<long long>(j) - static_cast<long long>(i) == k;
      nlohmann::json value =
        floats ? nlohmann::json(one ? 1.0 : 0.0) : nlohmann::json(one ? 1 : 0);
      row["elts"].push_back({{"_type", "Constant"}, {"value", value}});
    }
    out["elts"].push_back(row);
  }
  return out;
}

// A size of `np.full` evaluated once, into a temporary, so a call in it is
// not left inside the list builder's expressions.
exprt numpy_call_expr::full_size_temporary(exprt size_expr)
{
  symbolt &size = converter_.create_tmp_symbol(
    call_, "$numpy_full_size$", size_expr.type(), exprt());
  const exprt symbol = python_expr::build_symbol(size);
  code_declt decl(symbol);
  decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(decl);
  if (size_expr.is_function_call())
  {
    code_function_callt &call = static_cast<code_function_callt &>(size_expr);
    call.lhs() = symbol;
    converter_.add_instruction(call);
    return symbol;
  }
  code_assignt init(symbol, size_expr);
  init.location() = decl.location();
  converter_.add_instruction(init);
  return symbol;
}

// A dimension of `np.eye`/`np.identity`, which must be a literal.
std::size_t numpy_call_expr::eye_dimension(const nlohmann::json &node)
{
  numeric_value value;
  if (!try_extract_numeric_constant(node, value) || !value.is_int)
    throw std::runtime_error(
      "TypeError: numpy.eye()/identity() requires literal integer dimensions");
  if (value.int_value < 0)
    throw std::runtime_error("ValueError: negative dimensions are not allowed");
  return static_cast<std::size_t>(value.int_value);
}

// The diagonal `np.eye(..., k=...)` sets; 0 for `np.identity`.
long long
numpy_call_expr::eye_diagonal_offset(const std::string &function) const
{
  const nlohmann::json *k = function == "eye" ? find_keyword_arg("k") : nullptr;
  if (k == nullptr)
    return 0;
  numeric_value value;
  if (!try_extract_numeric_constant(*k, value) || !value.is_int)
    throw std::runtime_error(
      "TypeError: numpy.eye() requires a literal integer k");
  return value.int_value;
}

exprt numpy_call_expr::literal_constructor_expr(const nlohmann::json &list)
{
  if (binds_static_array(list))
  {
    exprt array =
      typed_static_array(list, type_handler_.get_typet(list["elts"]));
    // The model's annotation types the name as a list or Any.
    converter_.current_lhs->type() = array.type();
    converter_.update_symbol(*converter_.current_lhs);
    return array;
  }
  const bool old_build_static_lists = converter_.build_static_lists;
  converter_.build_static_lists = false;
  exprt expr = converter_.get_expr(list);
  converter_.build_static_lists = old_build_static_lists;
  return expr;
}

exprt numpy_call_expr::get_arange_expr()
{
  // A keyword other than dtype= (device=, like=) changes arange() in ways
  // the literal materialization below does not model; fall back to the
  // operational model for it rather than silently ignoring the keyword.
  if (!has_only_dtype_or_endpoint_keywords(call_))
    return function_call_expr::get();

  const nlohmann::json resolved_args =
    call_.contains("args")
      ? resolve_arange_call_args(
          call_["args"], converter_.current_function_name(), converter_.ast())
      : nlohmann::json::array();

  // np.arange(...) with constant, small arguments is materialized to a
  // literal list directly, avoiding the operational model's while-loop
  // list-concatenation implementation (models/numpy.py's arange()), which
  // is disproportionately expensive to symbolically execute even for a
  // handful of elements. Although real np.arange() returns an ndarray, this
  // frontend materializes it as a list-like runtime object for consistency
  // with build_static_lists, disabled the same way full()/eye()/identity()/
  // linspace() already do it -- a plain static array here would not
  // compare equal to a `[]`-literal PyListObj.
  const arange_materialize_result result = materialize_arange_ex(resolved_args);
  if (result.list)
  {
    exprt expr = literal_constructor_expr(
      *materialize_arange_dtype(resolved_args, get_dtype()));
    if (converter_.current_lhs)
    {
      converter_.current_lhs->type() = expr.type();
      converter_.update_symbol(*converter_.current_lhs);
    }
    return expr;
  }

  switch (result.reason)
  {
  case arange_decline_reason::bad_arity:
    throw std::runtime_error(
      "TypeError: numpy.arange() expects 1 to 3 arguments");
  case arange_decline_reason::zero_step:
    throw std::runtime_error(
      "ValueError: numpy.arange() step must not be zero");
  case arange_decline_reason::too_many_elements:
    throw std::runtime_error(
      "TypeError: numpy.arange() range exceeds the supported element limit "
      "of " +
      std::to_string(max_materialized_arange_elements));
  case arange_decline_reason::non_constant:
  case arange_decline_reason::none:
  default:
    break;
  }

  // Non-constant arguments (e.g. a function parameter) cannot be
  // materialized this way; falling back to the operational model here
  // hangs past any practical timeout instead of producing a verdict, so
  // this is rejected explicitly and quickly instead.
  throw std::runtime_error(
    "TypeError: numpy.arange() currently supports constant numeric inputs "
    "only");
}

nlohmann::json numpy_call_expr::resolve_literal_numpy_array_input(
  nlohmann::json arr_arg,
  const std::string &function_name,
  bool inline_only)
{
  if (
    !inline_only && arr_arg.value("_type", std::string()) == "Name" &&
    !json_utils::has_multiple_assignments_in_scope(
      arr_arg["id"], converter_.current_function_name(), converter_.ast()))
  {
    nlohmann::json resolved = json_utils::find_var_decl(
      arr_arg["id"], converter_.current_function_name(), converter_.ast());
    if (resolved.contains("value") && resolved["value"].is_object())
      arr_arg = resolved["value"];
  }

  // `np.sort(identity(x))`/`np.sort(y)` with `y = identity(x)`: the argument
  // (after the Name resolution above) may itself be a Call to a simple, pure
  // user function -- the same nested-call shape try_inline_pure_call_arg
  // already resolves for the reducers' own literal-array-input path. A
  // no-op for anything that isn't a Call.
  arr_arg = try_inline_pure_call_arg(arr_arg);

  auto literal_arg = get_literal_numpy_array_arg(arr_arg);
  if (literal_arg.has_value())
    return std::move(*literal_arg);

  // get_literal_numpy_array_arg only reads a raw List or a literal
  // np.array(<list>) call; a shape-based constructor (zeros/ones/full/eye/
  // identity/linspace/arange), with or without a dtype= keyword, needs the
  // same reconstruction transpose's Name-branch and reducers already use.
  if (
    std::optional<nlohmann::json> materialized =
      materialize_numpy_constructor_array(arr_arg, converter_.ast()))
    return std::move(*materialized);

  throw std::runtime_error(
    "TypeError: numpy." + function_name + "() currently supports only " +
    (inline_only ? "inline literal" : "literal") + " numpy.array inputs");
}

nlohmann::json
numpy_call_expr::try_inline_pure_call_arg(nlohmann::json arg) const
{
  if (arg.value("_type", "") != "Call")
    return arg;

  std::optional<nlohmann::json> ret_val =
    converter_.select_return_value_for_call(arg);
  if (!ret_val || !converter_.return_value_uses_call_argument(*ret_val, arg))
    return arg;

  return converter_.substitute_call_arguments(*ret_val, arg);
}

// numpy.argsort()'s axis= keyword: absent leaves both outputs at their
// default (flatten=false, axis=-1); None sets flatten; otherwise a literal
// integer axis, or throws. Split out of handle_argsort_call to keep that
// function's own decision count down.
static void parse_argsort_axis_keyword(
  const nlohmann::json *axis_kw,
  bool &flatten,
  long long &axis)
{
  if (axis_kw == nullptr)
    return;

  if (is_json_none_literal(*axis_kw))
  {
    flatten = true;
    return;
  }

  numeric_value axis_value;
  if (!try_extract_numeric_constant(*axis_kw, axis_value) || !axis_value.is_int)
    throw std::runtime_error(
      "TypeError: numpy.argsort() axis must be a literal integer or None");
  axis = axis_value.int_value;
}

// Resolves numpy.argsort()'s axis argument, positional (call_["args"][1]) or
// keyword (axis=), rejecting a call that supplies both. Split out of
// handle_argsort_call to keep its own decision count down.
const nlohmann::json *numpy_call_expr::resolve_argsort_axis_node() const
{
  const nlohmann::json *axis_kw = find_keyword_arg("axis");
  if (call_["args"].size() == 2 && axis_kw != nullptr)
    throw std::runtime_error(
      "TypeError: numpy.argsort() got multiple values for argument 'axis'");
  return call_["args"].size() == 2 ? &call_["args"][1] : axis_kw;
}

exprt numpy_call_expr::handle_argsort_call()
{
  const std::string &function = function_id_.get_function();
  // axis is positional-or-keyword in numpy.argsort(), and the method-call
  // rewrite prepends the receiver for a.argsort(0), producing the same
  // 2-positional-arg shape as np.argsort(a, 0); accept both.
  if (call_["args"].empty() || call_["args"].size() > 2)
    throw std::runtime_error(
      "TypeError: numpy.argsort() expects 1 or 2 positional arguments");

  bool argsort_flatten = false;
  long long argsort_axis = -1;
  parse_argsort_axis_keyword(
    resolve_argsort_axis_node(), argsort_flatten, argsort_axis);

  if (const nlohmann::json *kind_kw = find_keyword_arg("kind"))
    validate_numpy_sort_kind_keyword_value(*kind_kw, "argsort");
  if (const nlohmann::json *stable_kw = find_keyword_arg("stable"))
    validate_numpy_stable_bool_keyword_value(*stable_kw, "argsort");

  if (
    numpy_reducer_has_unsupported_keywords_besides(
      call_, {"axis", "kind", "stable"}))
    throw std::runtime_error(
      "TypeError: numpy.argsort() does not support kind or order "
      "arguments yet");

  if (
    auto materialized = converter_.build_numpy_descriptor_materialized_elements(
      call_["args"][0],
      "TypeError: numpy.argsort() currently supports rank 1 or 2 "
      "arrays"))
  {
    std::vector<exprt> elems = materialized->second;
    if (elems.empty())
      throw std::runtime_error(
        "TypeError: numpy.argsort() currently supports only constant arrays");
    if (elems.size() > max_numpy_sort_elements)
      throw std::runtime_error(
        "TypeError: numpy.argsort() currently supports arrays up to " +
        std::to_string(max_numpy_sort_elements) + " elements");

    const typet elem_type = elems.front().type();
    return build_numpy_sort_or_argsort_result(
      converter_,
      type_handler_,
      materialized->first,
      std::move(elems),
      argsort_flatten,
      argsort_axis,
      /*want_indices=*/true,
      elem_type);
  }

  if (argsort_flatten || (argsort_axis != 0 && argsort_axis != -1))
    throw std::runtime_error(
      "TypeError: numpy.argsort() currently supports 1-D arrays only");

  nlohmann::json arr_arg =
    resolve_literal_numpy_array_input(call_["args"][0], function, false);

  std::vector<std::size_t> shape;
  if (!get_literal_shape(arr_arg, shape) || shape.size() != 1)
    throw std::runtime_error(
      "TypeError: numpy.argsort() currently supports 1-D arrays only");

  const auto &elements = arr_arg["elts"];
  std::vector<std::size_t> indices(elements.size());
  for (std::size_t i = 0; i < indices.size(); ++i)
    indices[i] = i;

  std::stable_sort(
    indices.begin(), indices.end(), [&](std::size_t lhs, std::size_t rhs) {
      return numeric_to_key(
               elements[lhs],
               "TypeError: numpy.argsort() array must contain finite numeric "
               "values") <
             numeric_to_key(
               elements[rhs],
               "TypeError: numpy.argsort() array must contain finite numeric "
               "values");
    });

  return converter_.get_expr(make_integer_list(indices));
}

// numpy.searchsorted()'s side= keyword ('left'/'right', default 'left');
// throws on any other keyword or an unrecognized side value. Split out of
// handle_searchsorted_call to keep that function's own decision count down.
// Parses a literal 'left'/'right' side value (a Constant string node),
// shared between the keyword and positional spellings of numpy.searchsorted's
// third argument.
static bool parse_searchsorted_side_value(const nlohmann::json &value)
{
  if (
    !value.is_object() || value.value("_type", std::string()) != "Constant" ||
    !value.contains("value") || !value["value"].is_string())
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() side must be 'left' or 'right'");

  const std::string side = value["value"].get<std::string>();
  if (side == "left")
    return false;
  if (side == "right")
    return true;
  throw std::runtime_error(
    "TypeError: numpy.searchsorted() side must be 'left' or 'right'");
}

// numpy.searchsorted()'s side= keyword (mapped to the `right` bool
// parse_searchsorted_side_value returns) and sorter= keyword (returned as
// the raw AST node, or nullptr if absent, so the caller can resolve it once
// it also knows about a positional sorter). Any other keyword is rejected
// explicitly.
static bool parse_searchsorted_keywords(
  const nlohmann::json &call,
  const nlohmann::json *&sorter_kw)
{
  bool right = false;
  sorter_kw = nullptr;
  if (!call.contains("keywords"))
    return right;

  for (const auto &kw : call["keywords"])
  {
    if (kw["_type"] != "keyword" || kw["arg"].is_null())
      continue;

    const std::string arg = kw["arg"].get<std::string>();
    if (arg == "side")
      right = parse_searchsorted_side_value(kw["value"]);
    else if (arg == "sorter")
      sorter_kw = &kw["value"];
    else
      throw std::runtime_error(
        "TypeError: numpy.searchsorted() keyword '" + arg +
        "' is not supported");
  }
  return right;
}

// True for a `np.argsort(...)`/`x.argsort()` call node (module or method
// form share the same Attribute shape). resolve_searchsorted_sorter treats
// either as "compute the stable argsort of arr_arg's own elements" --
// reusing whatever array argsort() was actually called on is out of scope,
// since the only sound, tested use of `sorter=argsort(...)` here is sorting
// the same array searchsorted is already searching.
static bool is_argsort_call(const nlohmann::json &node)
{
  return node.value("_type", std::string()) == "Call" &&
         node.contains("func") &&
         node["func"].value("_type", std::string()) == "Attribute" &&
         node["func"].value("attr", std::string()) == "argsort";
}

// The stable argsort of `arr`'s own literal elements, as plain indices.
// Shared by resolve_searchsorted_sorter's argsort-call case and (in
// principle) any other caller needing the same permutation numpy.argsort()
// would compute over a literal array.
static std::vector<std::size_t>
stable_argsort_of(const nlohmann::json &arr, const std::string &diagnostic)
{
  const auto &elements = arr["elts"];
  std::vector<std::size_t> indices(elements.size());
  for (std::size_t i = 0; i < indices.size(); ++i)
    indices[i] = i;
  std::stable_sort(
    indices.begin(), indices.end(), [&](std::size_t lhs, std::size_t rhs) {
      return numeric_to_key(elements[lhs], diagnostic) <
             numeric_to_key(elements[rhs], diagnostic);
    });
  return indices;
}

// Follows `node` through a single-assignment Name binding to the value it
// was assigned, or returns `node` unchanged for anything else (a
// multiply-assigned name, or an expression that isn't a Name at all).
// Shared by resolve_searchsorted_sorter and resolve_searchsorted_value_vector,
// which both need to see through a local variable before inspecting its
// literal shape.
static nlohmann::json
resolve_single_assignment_name(nlohmann::json node, python_converter &converter)
{
  if (
    node.value("_type", std::string()) != "Name" ||
    json_utils::has_multiple_assignments_in_scope(
      node["id"], converter.current_function_name(), converter.ast()))
    return node;

  nlohmann::json resolved = json_utils::find_var_decl(
    node["id"], converter.current_function_name(), converter.ast());
  if (resolved.contains("value") && resolved["value"].is_object())
    return resolved["value"];
  return node;
}

// True when `node` (already known to be an is_argsort_call node) sorts the
// bare Name `array_name` -- either `array_name.argsort()` (method form) or
// `np.argsort(array_name)` (module form). resolve_searchsorted_sorter uses
// this to confirm sorter=argsort(...) reuses the same array searchsorted is
// searching (see is_argsort_call for why that is the only case it computes
// directly) instead of accepting an unrelated array's argsort by callee
// spelling alone.
static bool argsort_call_targets_array(
  const nlohmann::json &node,
  const std::string &array_name,
  const nlohmann::json &ast)
{
  const nlohmann::json &receiver = node["func"]["value"];
  if (
    receiver.value("_type", std::string()) == "Name" &&
    is_imported_numpy_module_alias(ast, receiver.value("id", std::string())))
    return node.contains("args") && !node["args"].empty() &&
           node["args"][0].value("_type", std::string()) == "Name" &&
           node["args"][0].value("id", std::string()) == array_name;

  return receiver.value("_type", std::string()) == "Name" &&
         receiver.value("id", std::string()) == array_name;
}

// Resolves `sorter_arg` (following it through a Name binding first) to a
// literal array of integer indices: either a literal list/tuple of integer
// Constants, or a np.argsort(...)/....argsort() call on `array_name` itself
// (computed directly, see is_argsort_call and argsort_call_targets_array).
// Throws explicitly for anything else -- a symbolic element, a non-literal
// expression, an argsort of an unrelated array -- rather than silently
// misreading it.
static std::vector<std::size_t> resolve_searchsorted_sorter(
  nlohmann::json sorter_arg,
  const nlohmann::json &arr_arg,
  const std::string &array_name,
  python_converter &converter)
{
  sorter_arg = resolve_single_assignment_name(sorter_arg, converter);

  if (is_argsort_call(sorter_arg))
  {
    if (!argsort_call_targets_array(sorter_arg, array_name, converter.ast()))
      throw std::runtime_error(
        "TypeError: numpy.searchsorted() sorter=argsort(...) must sort the "
        "same array being searched");
    return stable_argsort_of(
      arr_arg,
      "TypeError: numpy.searchsorted() array must contain finite numeric "
      "values");
  }

  std::optional<nlohmann::json> literal =
    get_literal_numpy_array_arg(sorter_arg);
  if (!literal)
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() sorter must be a literal array of "
      "indices");

  std::vector<std::size_t> result;
  result.reserve((*literal)["elts"].size());
  for (const nlohmann::json &elt : (*literal)["elts"])
  {
    if (
      elt.value("_type", std::string()) != "Constant" ||
      !elt.contains("value") || !elt["value"].is_number_integer())
      throw std::runtime_error(
        "TypeError: numpy.searchsorted() sorter must be a literal array of "
        "indices");
    result.push_back(static_cast<std::size_t>(elt["value"].get<int64_t>()));
  }
  return result;
}

static std::optional<std::vector<std::size_t>>
resolve_searchsorted_literal_sorter_indices(
  nlohmann::json sorter_arg,
  python_converter &converter)
{
  sorter_arg = resolve_single_assignment_name(sorter_arg, converter);
  if (is_argsort_call(sorter_arg))
    return std::nullopt;

  std::optional<nlohmann::json> literal =
    get_literal_numpy_array_arg(sorter_arg);
  if (!literal)
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() sorter must be a literal array of "
      "indices");

  std::vector<std::size_t> result;
  result.reserve((*literal)["elts"].size());
  for (const nlohmann::json &elt : (*literal)["elts"])
  {
    if (
      elt.value("_type", std::string()) != "Constant" ||
      !elt.contains("value") || !elt["value"].is_number_integer())
      throw std::runtime_error(
        "TypeError: numpy.searchsorted() sorter must be a literal array of "
        "indices");
    result.push_back(static_cast<std::size_t>(elt["value"].get<int64_t>()));
  }
  return result;
}

// Validates `sorter` is a permutation of arr_arg's own index range, and
// builds the virtually-reordered `arr_arg[sorter]` searchsorted actually
// searches -- the same array numpy.searchsorted(a, v, sorter=sorter) would
// search, letting an otherwise-unsorted `a` be searched via `sorter` instead
// of requiring `a` itself to already be sorted.
static nlohmann::json apply_searchsorted_sorter(
  const nlohmann::json &arr_arg,
  const std::vector<std::size_t> &sorter)
{
  if (sorter.size() != arr_arg["elts"].size())
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() sorter must be a 1-D array matching "
      "the input length");

  std::vector<bool> seen(sorter.size(), false);
  for (std::size_t idx : sorter)
  {
    if (idx >= sorter.size())
      throw std::runtime_error(
        "ValueError: numpy.searchsorted() sorter index out of range");
    if (seen[idx])
      throw std::runtime_error(
        "ValueError: numpy.searchsorted() sorter is not a valid "
        "permutation");
    seen[idx] = true;
  }

  nlohmann::json reordered;
  reordered["_type"] = "List";
  reordered["elts"] = nlohmann::json::array();
  for (std::size_t idx : sorter)
    reordered["elts"].push_back(arr_arg["elts"][idx]);
  return reordered;
}

static std::vector<exprt> apply_searchsorted_descriptor_sorter(
  const std::vector<exprt> &values,
  const std::vector<std::size_t> &sorter)
{
  if (sorter.size() != values.size())
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() sorter must be a 1-D array matching "
      "the input length");

  std::vector<bool> seen(sorter.size(), false);
  for (std::size_t idx : sorter)
  {
    if (idx >= sorter.size())
      throw std::runtime_error(
        "ValueError: numpy.searchsorted() sorter index out of range");
    if (seen[idx])
      throw std::runtime_error(
        "ValueError: numpy.searchsorted() sorter is not a valid "
        "permutation");
    seen[idx] = true;
  }

  std::vector<exprt> reordered;
  reordered.reserve(sorter.size());
  for (std::size_t idx : sorter)
    reordered.push_back(values[idx]);
  return reordered;
}

// True when `value_arg` (following it through a Name binding first, like
// resolve_literal_numpy_array_input does for the array argument) is a
// literal 1-D vector of values -- a List/Tuple literal, or a literal
// np.array(...) -- rather than a single scalar value:
// np.searchsorted(a, [2, 6])/np.searchsorted(a, (2, 6)). Declines (nullopt)
// for anything that isn't one of those shapes, so the caller falls back to
// the existing single-value path. Throws explicitly for a 2-D-shaped vector
// (a nested List/Tuple element) rather than silently misreading it.
static std::optional<nlohmann::json> resolve_searchsorted_value_vector(
  nlohmann::json value_arg,
  python_converter &converter)
{
  value_arg = resolve_single_assignment_name(value_arg, converter);

  const std::string type = value_arg.value("_type", std::string());
  nlohmann::json elts;
  if (type == "List" || type == "Tuple")
  {
    if (!value_arg.contains("elts") || !value_arg["elts"].is_array())
      return std::nullopt;
    elts = value_arg["elts"];
  }
  else if (
    std::optional<nlohmann::json> literal =
      get_literal_numpy_array_arg(value_arg))
    elts = (*literal)["elts"];
  else
    return std::nullopt;

  for (const nlohmann::json &elt : elts)
  {
    const std::string elt_type = elt.value("_type", std::string());
    if (elt_type == "List" || elt_type == "Tuple")
      throw std::runtime_error(
        "TypeError: numpy.searchsorted() values must be a 1-D vector of "
        "literals");
  }

  nlohmann::json result;
  result["_type"] = "List";
  result["elts"] = std::move(elts);
  return result;
}

// A `<id> = <ast>`-shaped Name node, sharing `ast`'s own source-location
// fields (several conversion paths key off lineno/col_offset for
// diagnostics). Split out of hoist_call_argument_into_temp so its Store and
// Load occurrences of the same temp share this one builder.
static nlohmann::json build_hoist_temp_name_node(
  const nlohmann::json &loc_source,
  const std::string &id,
  const char *ctx)
{
  nlohmann::json node;
  node["_type"] = "Name";
  node["id"] = id;
  node["ctx"] = {{"_type", ctx}};
  for (const char *key :
       {"lineno", "col_offset", "end_lineno", "end_col_offset"})
    if (loc_source.contains(key))
      node[key] = loc_source[key];
  return node;
}

// Evaluates `call_node` (a call to a user function) exactly once by
// synthesizing `<temp> = call_node` and converting it through the normal
// assignment pipeline (get_var_assign, via
// python_converter::emit_statement_into_current_block) -- the same
// mechanism a real `tmp = make()` statement goes through, so side effects
// execute once and the temp's numpy array metadata is registered exactly
// like any other local-array-return assignment (see
// get_function_definition's local-array-return handling). Returns a Name
// node the caller (resolve_searchsorted_array_via_descriptor,
// try_hoist_call_arg_for_view_method) can then treat like any
// variable-bound array; nullopt when there is no current block to emit
// into (e.g. converting outside statement context).
std::optional<nlohmann::json>
numpy_call_expr::hoist_call_argument_into_temp(const nlohmann::json &call_node)
{
  static int counter = 0;
  const std::string temp_id =
    "__np_hoisted_call_arg$" + std::to_string(++counter);

  nlohmann::json synthetic;
  synthetic["_type"] = "Assign";
  synthetic["targets"] = nlohmann::json::array(
    {build_hoist_temp_name_node(call_node, temp_id, "Store")});
  synthetic["value"] = call_node;
  for (const char *key :
       {"lineno", "col_offset", "end_lineno", "end_col_offset"})
    if (call_node.contains(key))
      synthetic[key] = call_node[key];

  if (!converter_.emit_statement_into_current_block(synthetic))
    return std::nullopt;

  return build_hoist_temp_name_node(call_node, temp_id, "Load");
}

// True for a plain call to a user-defined function (`make(...)`), as
// opposed to a numpy module/method call (`np.array(...)`, `a.argsort()`) --
// the only shape hoist_call_argument_into_temp is meant to hoist. A numpy
// call has its own, already-tested resolution paths
// (materialize_numpy_constructor_array and friends); hoisting it too would
// just add an unnecessary temp assignment around already-working cases.
static bool is_user_function_call(const nlohmann::json &node)
{
  return node.value("_type", std::string()) == "Call" &&
         node.contains("func") && node["func"].is_object() &&
         node["func"].value("_type", std::string()) == "Name";
}

// Resolves `raw_arg` -- a Name already bound to a concrete numpy array, or a
// call to a user function returning one (direct, or via a local variable) --
// through the same descriptor-materialization path sort()/argsort() already
// use for a Name (build_numpy_descriptor_materialized_elements), instead of
// searchsorted's own AST-literal-tracing-only resolution. A Call is hoisted
// into a temporary first (see hoist_call_argument_into_temp) so the same
// Name-based materialization applies uniformly afterwards. Declines
// (nullopt) for anything build_numpy_descriptor_materialized_elements
// itself declines, or a non-1-D shape.
//
// Unlike the AST-literal path, these elements are index expressions into
// the array's own symbol (not JSON literals), even when that array was
// built from a literal constructor -- so handle_searchsorted_call's
// position computation over this path stays entirely at the exprt level
// (build_searchsorted_position_expr), the same style
// build_numpy_sort_or_argsort_result's bubble sort already uses, rather
// than trying to read a compile-time value back out of them.
std::optional<std::vector<exprt>>
numpy_call_expr::resolve_searchsorted_array_via_descriptor(
  const nlohmann::json &raw_arg)
{
  nlohmann::json name_node;
  if (raw_arg.value("_type", std::string()) == "Name")
    name_node = raw_arg;
  else if (is_user_function_call(raw_arg))
  {
    std::optional<nlohmann::json> hoisted =
      hoist_call_argument_into_temp(raw_arg);
    if (!hoisted)
      return std::nullopt;
    name_node = std::move(*hoisted);
  }
  else
    return std::nullopt;

  auto materialized = converter_.build_numpy_descriptor_materialized_elements(
    name_node,
    "TypeError: numpy.searchsorted() currently supports 1-D arrays only");
  if (!materialized || materialized->first.size() != 1)
    return std::nullopt;

  return materialized->second;
}

// sorter=argsort(<the same array>) over a descriptor-resolved array
// (resolve_searchsorted_array_via_descriptor -- elements are index
// expressions into a local array, not JSON literals, so they are almost
// never is_constant() and can't be re-extracted as compile-time indices).
// bubble_sort_numpy_paired already builds a stable sort as an if_exprt
// chain over arbitrary elements, concrete or symbolic alike (the same
// mechanism numpy.sort()/argsort() themselves use); sorting a copy of
// `values` with it computes exactly the array searchsorted(a, v,
// sorter=argsort(a)) searches (a[sorter]), without needing the permutation
// indices at all. Scoped to argsort() of the same array -- the only sound,
// tested use of sorter=argsort(...) the AST-literal path (resolve_
// searchsorted_sorter) supports either -- so an unrelated array's argsort or
// a literal index array here still falls through to the caller's own
// "cannot resolve" diagnostic instead of being silently accepted.
std::optional<std::vector<exprt>>
numpy_call_expr::resolve_searchsorted_sorted_values_via_descriptor(
  const nlohmann::json &raw_arg,
  const nlohmann::json &sorter_node,
  const std::string &array_name)
{
  const bool same_array_argsort =
    is_argsort_call(sorter_node) &&
    argsort_call_targets_array(sorter_node, array_name, converter_.ast());
  if (is_argsort_call(sorter_node) && !same_array_argsort)
    return std::nullopt;

  std::optional<std::vector<exprt>> values =
    resolve_searchsorted_array_via_descriptor(raw_arg);
  if (!values)
    return std::nullopt;

  if (same_array_argsort)
  {
    // Matches the cap sort()/argsort() themselves enforce on the same
    // conversion-time-unrolled comparison network (bubble_sort_numpy_paired).
    if (values->size() > max_numpy_sort_elements)
      throw std::runtime_error(
        "TypeError: numpy.searchsorted() sorter supports arrays up to " +
        std::to_string(max_numpy_sort_elements) + " elements");

    std::vector<exprt> sorted_values = *values;
    bubble_sort_numpy_paired(sorted_values, nullptr);
    return sorted_values;
  }

  std::optional<std::vector<std::size_t>> sorter =
    resolve_searchsorted_literal_sorter_indices(sorter_node, converter_);
  if (!sorter)
    return std::nullopt;

  return apply_searchsorted_descriptor_sorter(*values, *sorter);
}

// Computes numpy.searchsorted()'s insertion index of `target` into `values`
// (assumed sorted; unlike the AST-literal path, sortedness isn't statically
// checked here since these elements are index expressions, not JSON
// literals) as an exprt: the count of elements satisfying <=/< target
// (right/left) -- built via if_exprt/binary_relation_exprt the same way
// build_numpy_sort_or_argsort_result's bubble sort computes its own
// comparisons, so this works uniformly whether `values`/`target` are
// concrete or symbolic, unlike a compile-time numeric extraction.
static exprt build_searchsorted_position_expr(
  python_converter &converter,
  const std::vector<exprt> &values,
  const exprt &target,
  bool right)
{
  auto make_index = [&](int64_t i) {
    nlohmann::json node{{"_type", "Constant"}, {"value", i}, {"kind", nullptr}};
    return converter.get_expr(node);
  };

  exprt count = make_index(0);
  for (const exprt &value : values)
  {
    const bool same_type = value.type() == target.type();
    exprt lhs = same_type ? value : numpy_cast_to_double(value);
    exprt rhs = same_type ? target : numpy_cast_to_double(target);
    binary_relation_exprt satisfied(lhs, right ? "<=" : "<", rhs);
    exprt inc = if_exprt(satisfied, make_index(1), make_index(0));
    count = python_expr::build_add(count, inc, count.type());
  }
  if (is_floatbv_type(python_expr::scalar_probe_type(target.type())))
  {
    exprt target_is_nan = python_expr::build_notequal(target, target);
    return if_exprt(target_is_nan, make_index(values.size()), count);
  }

  return count;
}

static exprt build_literal_searchsorted_position_expr(
  python_converter &converter,
  const nlohmann::json &search_space,
  const nlohmann::json &value_node,
  bool right)
{
  std::vector<exprt> values;
  values.reserve(search_space["elts"].size());
  for (const nlohmann::json &element : search_space["elts"])
    values.push_back(converter.get_expr(element));
  return build_searchsorted_position_expr(
    converter, values, converter.get_expr(value_node), right);
}

static std::optional<exprt> try_build_literal_searchsorted_position(
  python_converter &converter,
  const nlohmann::json &search_space,
  const nlohmann::json &value_node,
  bool right)
{
  try
  {
    numeric_to_key(
      value_node, "TypeError: numpy.searchsorted() requires a literal value");
    return std::nullopt;
  }
  catch (const std::runtime_error &)
  {
    if (
      value_node.value("_type", std::string()) == "Constant" &&
      (!value_node.contains("value") || !value_node["value"].is_number()))
      throw;
    return build_literal_searchsorted_position_expr(
      converter, search_space, value_node, right);
  }
}

static exprt build_searchsorted_index_constant(
  python_converter &converter,
  std::size_t index)
{
  nlohmann::json position;
  position["_type"] = "Constant";
  position["value"] = static_cast<int64_t>(index);
  return converter.get_expr(position);
}

exprt numpy_call_expr::handle_searchsorted_call_over_descriptor(
  std::vector<exprt> values,
  bool right)
{
  const nlohmann::json &value_arg = call_["args"][1];
  if (
    std::optional<nlohmann::json> vector_values =
      resolve_searchsorted_value_vector(value_arg, converter_))
  {
    std::vector<exprt> positions;
    positions.reserve((*vector_values)["elts"].size());
    for (const nlohmann::json &value_node : (*vector_values)["elts"])
      positions.push_back(build_searchsorted_position_expr(
        converter_, values, converter_.get_expr(value_node), right));
    // build_1d_numpy_array_value reads elems.front(); an empty `v` (e.g.
    // np.searchsorted(a, [])) has no element to take a type from, so build
    // the (empty) integer-index list the same way the AST-literal path's
    // own empty-values case already does.
    if (positions.empty())
      return converter_.get_expr(make_integer_list({}));
    return build_1d_numpy_array_value(positions, type_handler_);
  }

  return build_searchsorted_position_expr(
    converter_, values, converter_.get_expr(value_arg), right);
}

// A user function call as the array argument only resolves through
// hoist_call_argument_into_temp, which refuses to emit its temp assignment
// during a discarded type-probe pass (would otherwise evaluate the call an
// extra time -- see safe_to_emit_side_effecting_statement). The AST-literal
// fallback handle_searchsorted_call falls to next cannot resolve a user
// function call at all, so without this a probe would throw and abort the
// enclosing assignment's own type inference before the real pass
// (in_rhs_type_probe_ false) ever runs. A same-shaped placeholder is all
// the probe needs; nullopt (not a probe-blocked user-function-call case)
// leaves handle_searchsorted_call's normal resolution unchanged.
std::optional<exprt> numpy_call_expr::try_searchsorted_probe_placeholder()
{
  if (
    !is_user_function_call(call_["args"][0]) ||
    converter_.safe_to_emit_side_effecting_statement())
    return std::nullopt;

  exprt placeholder = converter_.get_expr(
    nlohmann::json{
      {"_type", "Constant"}, {"value", int64_t{0}}, {"kind", nullptr}});
  if (resolve_searchsorted_value_vector(call_["args"][1], converter_))
    return build_1d_numpy_array_value({placeholder}, type_handler_);
  return placeholder;
}

// The AST-literal resolution only (row/col view, or the literal-array-input
// fallback), declining (nullopt) rather than throwing so
// handle_searchsorted_call can try the descriptor fallback first and only
// surface this path's own diagnostic if that also declines.
std::optional<nlohmann::json>
numpy_call_expr::try_resolve_searchsorted_literal_array(
  const std::string &function)
{
  nlohmann::json arr_arg = call_["args"][0];
  try
  {
    if (!resolve_literal_numpy_row_or_col_view(arr_arg, converter_))
      arr_arg = resolve_literal_numpy_array_input(arr_arg, function, false);
    return arr_arg;
  }
  catch (const std::runtime_error &)
  {
    return std::nullopt;
  }
}

// `values[i] <= values[i+1]` for every adjacent pair, cast to a common type
// the same way build_searchsorted_position_expr's own comparisons are, so
// mixed int/float elements compare correctly.
static exprt build_is_sorted_expr(const std::vector<exprt> &values)
{
  exprt result = true_exprt();
  for (std::size_t i = 0; i + 1 < values.size(); ++i)
  {
    const bool same_type = values[i].type() == values[i + 1].type();
    exprt lhs = same_type ? values[i] : numpy_cast_to_double(values[i]);
    exprt rhs = same_type ? values[i + 1] : numpy_cast_to_double(values[i + 1]);
    exprt cmp = binary_relation_exprt(lhs, "<=", rhs);
    result = i == 0 ? cmp : and_exprt(result, cmp);
  }
  return result;
}

// resolve_searchsorted_array_via_descriptor plus the dispatch to
// handle_searchsorted_call_over_descriptor, as a single nullopt-on-decline
// step.
//
// Unlike the AST-literal path (resolve_searchsorted_space's is_sorted_
// numeric_list check), these elements are index expressions, not JSON
// literals, so sortedness can't be validated at conversion time (see
// resolve_searchsorted_array_via_descriptor's own doc). Silently computing
// build_searchsorted_position_expr's result over an actually-unsorted array
// returns a value that doesn't match numpy.searchsorted()'s own binary
// search (soundness gap caught in review: `np.searchsorted(make(), v)`
// over an unsorted local-array-return used to give a wrong-looking index
// that could pass a user assertion it shouldn't). Emitting the same check
// as a runtime ASSERT instead moves the validation to where it *can* be
// decided -- symbolic execution, once the array's concrete values are
// known -- so an unsorted array is still caught, just as a violated
// property instead of a conversion-time diagnostic. Skipped during a
// discarded type-probe pass, matching every other side-effecting emission
// in this file.
std::optional<exprt>
numpy_call_expr::try_searchsorted_call_over_descriptor(bool right)
{
  std::optional<std::vector<exprt>> descriptor_values =
    resolve_searchsorted_array_via_descriptor(call_["args"][0]);
  if (!descriptor_values)
    return std::nullopt;

  if (
    descriptor_values->size() > 1 &&
    converter_.safe_to_emit_side_effecting_statement())
  {
    code_assertt sorted_assert(build_is_sorted_expr(*descriptor_values));
    sorted_assert.location() = converter_.get_location_from_decl(call_);
    sorted_assert.location().comment(
      "numpy.searchsorted() requires the input array to be sorted");
    converter_.add_instruction(sorted_assert);
  }

  return handle_searchsorted_call_over_descriptor(
    std::move(*descriptor_values), right);
}

// Validates `arr_arg`'s shape (1-D) and, applying `sorter_node` if given
// (validating it against `array_name`) or otherwise the array's own
// sortedness, returns the space handle_searchsorted_call_over_literal
// actually searches. Split out of handle_searchsorted_call to keep that
// function's own decision count down.
nlohmann::json numpy_call_expr::resolve_searchsorted_space(
  nlohmann::json arr_arg,
  const nlohmann::json *sorter_node,
  const std::string &array_name)
{
  std::vector<std::size_t> shape;
  if (!get_literal_shape(arr_arg, shape) || shape.size() != 1)
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() currently supports 1-D arrays only");

  if (sorter_node != nullptr)
  {
    nlohmann::json sorted_space = apply_searchsorted_sorter(
      arr_arg,
      resolve_searchsorted_sorter(
        *sorter_node, arr_arg, array_name, converter_));
    if (!is_sorted_numeric_list(
          sorted_space,
          "TypeError: numpy.searchsorted() array must contain finite "
          "numeric values"))
      throw std::runtime_error(
        "ValueError: numpy.searchsorted() requires the input array to be "
        "sorted");
    return sorted_space;
  }

  if (!is_sorted_numeric_list(
        arr_arg,
        "TypeError: numpy.searchsorted() array must contain finite "
        "numeric values"))
    throw std::runtime_error(
      "ValueError: numpy.searchsorted() requires the input array to be "
      "sorted");
  return arr_arg;
}

// handle_searchsorted_call's final step over an AST-literal `search_space`:
// a vector value (an index per element) or a scalar value (a single
// index), mirroring handle_searchsorted_call_over_descriptor's own
// vector-or-scalar dispatch for the descriptor-resolved path.
exprt numpy_call_expr::handle_searchsorted_call_over_literal(
  nlohmann::json search_space,
  bool right)
{
  const nlohmann::json &value_arg = call_["args"][1];
  if (
    std::optional<nlohmann::json> values =
      resolve_searchsorted_value_vector(value_arg, converter_))
  {
    std::vector<exprt> positions;
    positions.reserve((*values)["elts"].size());
    for (const nlohmann::json &value : (*values)["elts"])
    {
      if (
        std::optional<exprt> symbolic = try_build_literal_searchsorted_position(
          converter_, search_space, value, right))
        positions.push_back(*symbolic);
      else
        positions.push_back(build_searchsorted_index_constant(
          converter_, searchsorted_position(search_space, value, right)));
    }
    if (positions.empty())
      return converter_.get_expr(make_integer_list({}));
    return build_1d_numpy_array_value(positions, type_handler_);
  }

  if (
    std::optional<exprt> symbolic = try_build_literal_searchsorted_position(
      converter_, search_space, value_arg, right))
    return *symbolic;

  return build_searchsorted_index_constant(
    converter_, searchsorted_position(search_space, value_arg, right));
}

std::optional<exprt>
numpy_call_expr::try_searchsorted_sorter_descriptor_fallback(
  const nlohmann::json *sorter_node,
  const std::string &array_name,
  bool right)
{
  if (sorter_node == nullptr)
    return try_searchsorted_call_over_descriptor(right);

  std::optional<std::vector<exprt>> sorted_values =
    resolve_searchsorted_sorted_values_via_descriptor(
      call_["args"][0], *sorter_node, array_name);
  if (!sorted_values)
    return std::nullopt;

  if (
    sorted_values->size() > 1 &&
    converter_.safe_to_emit_side_effecting_statement())
  {
    code_assertt sorted_assert(build_is_sorted_expr(*sorted_values));
    sorted_assert.location() = converter_.get_location_from_decl(call_);
    sorted_assert.location().comment(
      "numpy.searchsorted() requires the input array to be sorted");
    converter_.add_instruction(sorted_assert);
  }

  return handle_searchsorted_call_over_descriptor(
    std::move(*sorted_values), right);
}

exprt numpy_call_expr::finish_searchsorted_call(
  std::optional<nlohmann::json> literal_arg,
  const nlohmann::json *sorter_node,
  const std::string &array_name,
  bool right)
{
  if (!literal_arg)
  {
    if (
      std::optional<exprt> result = try_searchsorted_sorter_descriptor_fallback(
        sorter_node, array_name, right))
      return *result;

    resolve_literal_numpy_array_input(
      call_["args"][0], function_id_.get_function(), false);
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() currently supports only literal "
      "numpy.array inputs");
  }

  nlohmann::json search_space;
  try
  {
    search_space = resolve_searchsorted_space(
      std::move(*literal_arg), sorter_node, array_name);
  }
  catch (const std::runtime_error &)
  {
    if (sorter_node != nullptr)
      throw;
    if (
      std::optional<exprt> result =
        try_searchsorted_call_over_descriptor(right))
      return *result;
    throw;
  }

  return handle_searchsorted_call_over_literal(std::move(search_space), right);
}

exprt numpy_call_expr::handle_searchsorted_call()
{
  const std::string &function = function_id_.get_function();
  if (call_["args"].size() < 2 || call_["args"].size() > 4)
    throw std::runtime_error(
      "TypeError: numpy.searchsorted() expects array and value arguments");

  const nlohmann::json *sorter_kw = nullptr;
  bool right = parse_searchsorted_keywords(call_, sorter_kw);

  // side and sorter are positional-or-keyword in real numpy
  // (searchsorted(a, v, side='left', sorter=None)): a 3rd/4th positional
  // argument wins over the matching keyword rather than conflicting with it,
  // matching the sort()/argsort() axis handling elsewhere in this file.
  if (call_["args"].size() >= 3)
    right = parse_searchsorted_side_value(call_["args"][2]);
  const nlohmann::json *sorter_node =
    call_["args"].size() == 4 ? &call_["args"][3] : sorter_kw;

  const std::string array_name =
    call_["args"][0].value("_type", std::string()) == "Name"
      ? call_["args"][0].value("id", std::string())
      : std::string();

  if (sorter_node == nullptr)
    if (std::optional<exprt> placeholder = try_searchsorted_probe_placeholder())
      return *placeholder;

  // The AST-literal path is tried first and wins whenever it resolves the
  // array; descriptor resolution is only a fallback for cases the AST cannot
  // trace, such as local-array-return function calls.
  return finish_searchsorted_call(
    try_resolve_searchsorted_literal_array(function),
    sorter_node,
    array_name,
    right);
}

void numpy_call_expr::parse_sort_axis_and_keywords(
  bool &flatten,
  long long &axis)
{
  auto parse_axis = [&](const nlohmann::json &axis_node) {
    if (is_json_none_literal(axis_node))
    {
      flatten = true;
      return;
    }

    numeric_value axis_value;
    if (
      !try_extract_numeric_constant(axis_node, axis_value) ||
      !axis_value.is_int)
    {
      throw std::runtime_error(
        "TypeError: numpy.sort() axis must be a literal integer or None");
    }
    axis = axis_value.int_value;
  };

  if (call_["args"].size() == 2)
    parse_axis(call_["args"][1]);

  if (!call_.contains("keywords"))
    return;

  for (const auto &kw : call_["keywords"])
  {
    if (kw["_type"] != "keyword" || kw["arg"].is_null())
      continue;

    const std::string arg = kw["arg"].get<std::string>();
    if (arg == "kind")
    {
      validate_numpy_sort_kind_keyword_value(kw["value"], "sort");
      continue;
    }
    if (arg != "axis")
      throw std::runtime_error(
        "TypeError: numpy.sort() keyword '" + arg + "' is not supported");

    if (call_["args"].size() == 2)
      throw std::runtime_error(
        "TypeError: numpy.sort() got multiple values for axis");
    parse_axis(kw["value"]);
  }
}

exprt numpy_call_expr::handle_sort_call()
{
  const std::string &function = function_id_.get_function();
  if (call_["args"].empty() || call_["args"].size() > 2)
    throw std::runtime_error(
      "TypeError: numpy.sort() expects 1 or 2 positional arguments");

  bool flatten = false;
  long long axis = -1;
  parse_sort_axis_and_keywords(flatten, axis);

  if (
    auto materialized = converter_.build_numpy_descriptor_materialized_elements(
      call_["args"][0],
      "TypeError: numpy.sort() currently supports rank 1 or 2 arrays"))
  {
    std::vector<exprt> elems = materialized->second;
    if (elems.empty())
      throw std::runtime_error(
        "TypeError: numpy.sort() currently supports only constant arrays");
    if (elems.size() > max_numpy_sort_elements)
      throw std::runtime_error(
        "TypeError: numpy.sort() currently supports arrays up to " +
        std::to_string(max_numpy_sort_elements) + " elements");

    const typet elem_type = elems.front().type();
    return build_numpy_sort_or_argsort_result(
      converter_,
      type_handler_,
      materialized->first,
      std::move(elems),
      flatten,
      axis,
      /*want_indices=*/false,
      elem_type);
  }

  nlohmann::json arr_arg =
    resolve_literal_numpy_array_input(call_["args"][0], function, false);

  std::vector<std::size_t> shape;
  if (!get_literal_shape(arr_arg, shape) || shape.empty())
    throw std::runtime_error(
      "TypeError: numpy.sort() currently supports only constant arrays");

  std::vector<nlohmann::json> elements;
  if (flatten)
  {
    flatten_json_list(arr_arg, elements);
  }
  else
  {
    if (shape.size() != 1 || (axis != 0 && axis != -1))
    {
      throw std::runtime_error(
        "TypeError: numpy.sort() axis " + std::to_string(axis) +
        " is not supported");
    }
    elements = arr_arg["elts"].get<std::vector<nlohmann::json>>();
  }

  return converter_.get_expr(make_sorted_numeric_list(std::move(elements)));
}

// `*_like`'s element type: `dtype=` overrides the base array's own element
// type (real numpy: np.zeros_like(base, dtype=X) casts, it does not require
// X == base's dtype), validated/normalized the same way the top-level
// constructor dtype= path already is, so an unsupported dtype rejects with
// the same diagnostic (ADR-NP principle 3). Split out of get() to keep that
// function's own decision count from growing further.
typet numpy_call_expr::resolve_like_element_type(const typet &base_type)
{
  const std::string like_dtype = get_dtype();
  if (is_numpy_complex_dtype(like_dtype))
    throw std::runtime_error(
      "TypeError: complex dtype is not supported in NumPy constructors yet");

  typet elem_type;
  if (like_dtype.empty())
    elem_type = type_utils::array_scalar_type(base_type);
  else
  {
    get_dtype_size();
    elem_type = get_typet_from_dtype();
  }

  if (is_complex_type(elem_type))
    throw std::runtime_error(
      "TypeError: complex dtype is not supported in NumPy constructors yet");
  return elem_type;
}

// full()/eye()/identity()/linspace()'s dtype= keyword (unlike np.array()'s
// own dispatch just below in get(), which already applies it via
// cast_numpy_literal_to_dtype) reached here without ever being read: the
// constructed list was returned as-is, so `np.full((1,), 3.7, dtype=int)`
// kept the literal 3.7 instead of truncating to 3 (found in review). Cast
// the finished literal list once, right before conversion, the same way
// np.array() already does.
nlohmann::json numpy_call_expr::apply_constructor_dtype(nlohmann::json node)
{
  const std::string dtype = get_dtype();
  return dtype.empty() ? node : cast_numpy_literal_to_dtype(node, dtype);
}

// transpose()/flatten()/ravel() (and `.T`, rewritten to np.transpose(...)
// ahead of here), and every other method classify_numpy_method_call's
// dispatch_rewrite_methods rewrites (sum/mean/min/max/prod/std/var/
// diagonal/argmin/argmax/argsort/searchsorted/reshape), only resolve a
// first argument that is a List or a Name (e.g. `x.transpose()` rewritten
// to `np.transpose(x)`), never a raw Call -- `np.eye(3).transpose()`
// (rewritten to `np.transpose(np.eye(3))`) falls through every dispatch
// below into a generic runtime-call fallback that either errors confusingly
// or silently produces a wrong NONDET result instead of the correct one (a
// soundness gap, not just a missing feature).
//
// The primary fix is a pure AST rewrite: materialize_numpy_constructor_array
// turns the raw constructor call into the same literal List node a Name
// bound to it would resolve to, so the rest of get() sees the
// already-correct List/Name case uniformly. Being a pure expression-level
// transform (no statement emitted, no side effect), it behaves identically
// whether this is the discarded type-probe pass or the real conversion --
// unlike hoisting into a temp, which needs a live current_block and would
// otherwise leave the probe's inferred type wrong (see
// hoist_call_argument_into_temp's own doc).
//
// materialize_numpy_constructor_array only understands a direct numpy
// constructor call; a raw Call to a user function (e.g. `make().T`) falls
// back to hoisting into a temp, exactly the mechanism
// hoist_call_argument_into_temp already uses for searchsorted's own
// local-array-return case.
//
// transpose/flatten/ravel are checked unconditionally -- np.transpose(f())
// module-form already resolved a raw Call argument correctly before this
// fix existed, so there is nothing to protect there. Every other method has
// no such standalone handling, so it is gated on the `_numpy_method_form`
// marker classify_numpy_method_call's rewrite stamps: only a call that
// reached here via the `.method()` rewrite carries it, so a genuine
// module-form call (`np.sum(f())`, already correctly handled by that
// dispatch's own inline-call resolution) is never affected. Among those,
// only sum/mean/min/max/argsort/searchsorted resolve a hoisted temp
// correctly (their Name-argument dispatch goes through descriptor
// materialization, which reads the GOTO-IR-side shape map the temp is
// registered in); reshape/prod/std/var/argmin/argmax/diagonal instead
// re-walk the *source* AST or a pointer-view map that a temp hoisted at
// conversion time can never appear in, so they raise a clean diagnostic
// instead (still a gap, but never a silently wrong NONDET result again).
//
// Called from build_result, ahead of get() and outside the class, so this
// check's own decision point doesn't add to get()'s own (already far over
// threshold) decision count. nullopt (not this shape) leaves get()'s
// normal dispatch unchanged; throws for the method-form-only-unsupported
// case above.
std::optional<exprt>
numpy_call_expr::try_hoist_call_arg_for_view_method(const std::string &function)
{
  if (
    call_["args"].empty() ||
    call_["args"][0].value("_type", std::string()) != "Call")
    return std::nullopt;

  static const std::set<std::string> always_allowed_functions = {
    "transpose", "flatten", "ravel"};
  // Every other dispatch_rewrite_methods name reaches here only via
  // classify_numpy_method_call's `.method()` rewrite (the `_numpy_method_
  // form` marker it stamps) -- a genuine module-form call (`np.sum(f())`)
  // is already handled correctly by that dispatch's own inline-call
  // resolution and must not be touched.
  const bool is_method_form = always_allowed_functions.count(function) != 0 ||
                              call_.value("_numpy_method_form", false);
  if (!is_method_form)
    return std::nullopt;

  const nlohmann::json &arg_call = call_["args"][0];

  // materialize_numpy_constructor_array is a pure, side-effect-free AST
  // rewrite that works uniformly for every dispatch (it produces the same
  // literal List a Name bound to the constructor would resolve to, which
  // every dispatch below -- including the ones excluded from the hoist
  // fallback further down -- already handles correctly for a Name/List
  // argument); try it first regardless of which function this is.
  //
  // Not every dispatch this reaches (sum/mean/min/max/argsort's own
  // descriptor-materialized path in particular) retypes the assignment
  // target the way transpose/flatten/ravel already do (see
  // retype_current_lhs_and_return's own doc) -- their Name-argument case
  // was previously only ever reached for an already-correctly-typed
  // tracked array or parameter, never a fresh assignment target still
  // carrying the static annotator's stale Any/pointer guess for this
  // chained-call shape. Applying it uniformly here, at the one call site
  // every widened method funnels through, is idempotent for the methods
  // that already retype internally and closes the gap for the ones that
  // do not.
  if (
    std::optional<nlohmann::json> materialized =
      materialize_numpy_constructor_array(arg_call, converter_.ast()))
  {
    nlohmann::json rewritten_call = call_;
    rewritten_call["args"][0] = std::move(*materialized);
    numpy_call_expr nested(function_id_, rewritten_call, converter_);
    return retype_current_lhs_and_return(converter_, nested.get());
  }

  // materialize declined (an unrecognized constructor like np.array, a
  // non-constant fill, or a genuine user function call): only the methods
  // whose Name-argument dispatch resolves through descriptor
  // materialization (build_numpy_descriptor_materialized_elements /
  // try_reduce_descriptor_call), not an AST-only find_var_decl lookup,
  // correctly see a temp hoisted at conversion time.
  static const std::set<std::string> method_form_only_functions = {
    "sum", "mean", "min", "max", "argsort", "searchsorted"};
  if (
    always_allowed_functions.count(function) == 0 &&
    method_form_only_functions.count(function) == 0)
  {
    // Every other dispatch_rewrite_methods name (reshape, prod/std/var,
    // argmin/argmax, diagonal) resolves its Name argument by re-walking
    // the *source* AST (resolve_numpy_var/find_var_decl) or, for
    // diagonal, building a pointer view keyed off tracked shape metadata
    // -- neither can see a temp hoisted at conversion time, which exists
    // only in the GOTO IR. Rather than falling through silently to the
    // generic runtime-call fallback (which produced a wrong NONDET result
    // for this exact shape), reject with a diagnostic naming the gap
    // explicitly (ADR-NP principle 3): still incomplete, but never
    // silently wrong.
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() chained directly on a constructor call with no intermediate "
      "variable is not supported yet; assign the constructor's result to "
      "a variable first");
  }

  std::optional<nlohmann::json> hoisted =
    hoist_call_argument_into_temp(arg_call);
  if (!hoisted)
  {
    // Discarded type-probe pass (or no current block to emit into):
    // hoisting would evaluate the argument an extra time -- see
    // safe_to_emit_side_effecting_statement. Declining here (rather than a
    // scalar placeholder) lets the enclosing assign's own Call-probe branch
    // raise its usual "cannot resolve" diagnostic instead of silently
    // mistyping the LHS as a scalar; the real pass (in_rhs_type_probe_
    // false, which retries with hoisting allowed) still converts correctly
    // whenever this shape reaches a live statement context.
    return std::nullopt;
  }

  nlohmann::json rewritten_call = call_;
  rewritten_call["args"][0] = std::move(*hoisted);
  numpy_call_expr nested(function_id_, rewritten_call, converter_);
  return retype_current_lhs_and_return(converter_, nested.get());
}

exprt numpy_call_expr::retype_current_lhs_and_return(
  python_converter &converter,
  exprt value)
{
  if (converter.current_lhs)
  {
    converter.current_lhs->type() = value.type();
    converter.update_symbol(*converter.current_lhs);
  }
  return value;
}

exprt numpy_call_expr::build_result(
  const symbol_id &function_id,
  const nlohmann::json &call,
  python_converter &converter)
{
  numpy_call_expr instance(function_id, call, converter);
  if (std::optional<exprt> hoisted = instance.try_hoist_array_arg())
    return *hoisted;
  if (
    std::optional<exprt> hoisted =
      instance.try_hoist_call_arg_for_view_method(function_id.get_function()))
    return *hoisted;
  return instance.get();
}

// A reducer over a numpy scalar (`a[1].sum()` on a 1-D array): the value
// itself, its position 0, or no spread.
exprt numpy_call_expr::reduce_scalar(
  const std::string &function,
  const exprt &value)
{
  if (function == "argmin" || function == "argmax")
    return gen_zero(long_long_int_type());
  if (function == "std" || function == "var")
    return from_double(0.0, double_type());
  if (function == "any" || function == "all")
    return typecast_exprt(value, bool_type());
  if (
    function == "mean" &&
    !is_floatbv_type(python_expr::scalar_probe_type(value.type())))
    return typecast_exprt(value, double_type());
  return value;
}

// A random array (`np.sum(np.random.random(3))`) or the subscript a reducer
// method was called on (`v[1].sum()`): an array the reducers only read once
// it is bound to a name.
bool numpy_call_expr::is_hoistable_array_arg(const nlohmann::json &call) const
{
  const nlohmann::json &arg = call["args"][0];
  return numpy_random::output_shape(arg, converter_.ast()) ||
         (call.value("_numpy_method_form", false) &&
          arg.value("_type", "") == "Subscript");
}

std::optional<exprt> numpy_call_expr::try_hoist_array_arg()
{
  static const std::set<std::string> reducers = {
    "sum",
    "prod",
    "mean",
    "min",
    "max",
    "argmin",
    "argmax",
    "std",
    "var",
    "any",
    "all"};
  if (
    !reducers.count(function_id_.get_function()) || call_["args"].empty() ||
    !converter_.current_block || converter_.converting_lambda_body_ ||
    converter_.in_contract_clause_ || !is_hoistable_array_arg(call_))
    return std::nullopt;

  // The temporary is bound where the call is evaluated: ahead of the
  // statement when it runs once, unconditionally, otherwise inside a
  // statement expression (an and/or tail, a while test). A type probe of an
  // assignment's value discards the expression, block included.
  code_blockt block;
  code_blockt *const saved_block = converter_.current_block;
  const bool probing = converter_.in_rhs_type_probe_;
  converter_.current_block = &block;
  converter_.in_rhs_type_probe_ = false;
  nlohmann::json rewritten = call_;
  rewritten["args"][0] = *hoist_call_argument_into_temp(call_["args"][0]);
  const exprt held = converter_.get_expr(rewritten["args"][0]);
  const exprt result = held.type().is_array() || held.type().is_pointer()
                         ? build_result(function_id_, rewritten, converter_)
                         : reduce_scalar(function_id_.get_function(), held);
  converter_.in_rhs_type_probe_ = probing;
  converter_.current_block = saved_block;

  if (converter_.can_emit_runtime_guard())
  {
    for (const auto &statement : block.operands())
      converter_.add_instruction(statement);
    return result;
  }
  code_expressiont value(result);
  value.location() = result.location();
  block.copy_to_operands(value);
  side_effect_exprt evaluated("statement_expression", result.type());
  evaluated.copy_to_operands(block);
  return evaluated;
}

// Complex arrays are stored, indexed and copied; the reducers read their
// elements as real numbers.
void numpy_call_expr::reject_array_copy_with_dtype(
  const std::string &function) const
{
  const auto &args = call_.value("args", nlohmann::json::array());
  if (
    function == "array" && !args.empty() &&
    args[0].value("_type", "") == "Name" &&
    !constructor_dtype_name(call_, converter_.ast()).empty() &&
    converter_.numpy_array_symbols_.count(
      converter_.resolve_name_symbol_id(args[0].value("id", ""))) != 0)
    throw std::runtime_error(
      "TypeError: numpy.array() of an array with dtype= is not supported");
}

// NumPy sums float16 through float32, and 8 or more elements pairwise; the
// model adds in order at the dtype's width.
void numpy_call_expr::reject_narrow_float_mean(
  const std::string &function,
  const nlohmann::json &arg) const
{
  if (function != "mean" && function != "sum")
    return;
  const auto dtype =
    arg.value("_type", "") == "Call"
      ? numpy_dtype_from_name(constructor_dtype_name(arg, converter_.ast()))
      : converter_.numpy_array_dtype(arg);
  if (
    !dtype || dtype->kind != numpy_dtypet::kindt::floating ||
    dtype->bits == 64 || (dtype->bits == 32 && narrow_float_mean_nodes(arg)))
    return;
  throw std::runtime_error(
    "TypeError: numpy." + function +
    "() over float16, or over 8 or more float32 elements, is not supported");
}

// Below 8 elements NumPy accumulates in order, at the dtype's width; above, its
// pairwise summation groups them differently.
std::optional<std::vector<nlohmann::json>>
numpy_call_expr::narrow_float_mean_nodes(const nlohmann::json &operand) const
{
  if (operand.value("_type", "") != "Name")
    return std::nullopt;
  auto nodes = complex_element_nodes(operand);
  if (!nodes || nodes->empty() || nodes->size() >= 8)
    return std::nullopt;
  return nodes;
}

std::optional<exprt>
numpy_call_expr::try_narrow_float_reduce(const std::string &function)
{
  const auto &args = call_.value("args", nlohmann::json::array());
  const nlohmann::json &func = call_["func"];
  if (args.empty() && func.value("_type", "") != "Attribute")
    return std::nullopt;
  const nlohmann::json &operand = args.empty() ? func["value"] : args[0];
  if (operand.value("_type", "") != "Name")
    return std::nullopt;
  const auto dtype = converter_.numpy_array_dtype(operand);
  if (
    !dtype || dtype->kind != numpy_dtypet::kindt::floating || dtype->bits == 64)
    return std::nullopt;
  reject_narrow_float_mean(function, operand);
  if (converter_.in_rhs_type_probe_)
    return gen_zero(dtype->element_type());
  return complex_value_reduce(function, *narrow_float_mean_nodes(operand));
}

// The name of the ufunc that has no NumPy loop for operands of `kind`:
// strings for any of these, and complex numbers for the real-only ones.
static std::optional<std::string>
refusing_ufunc(const std::string &function, numpy_dtypet::kindt kind)
{
  static const std::map<std::string, std::string> real_only = {
    {"floor_divide", "floor_divide"},
    {"remainder", "remainder"},
    {"mod", "remainder"},
    {"fmod", "fmod"},
    {"fabs", "fabs"}};
  if (const auto name = real_only.find(function); name != real_only.end())
    return kind == numpy_dtypet::kindt::string ||
               kind == numpy_dtypet::kindt::complex
             ? std::optional<std::string>(name->second)
             : std::nullopt;
  if (function != "float_power" && function != "reciprocal")
    return std::nullopt;
  return kind == numpy_dtypet::kindt::string
           ? std::optional<std::string>(function)
           : std::nullopt;
}

void numpy_call_expr::reject_unmodelled_operands(
  const std::string &function) const
{
  using kindt = numpy_dtypet::kindt;
  static const std::set<std::string> over_complex_numbers = {
    "min",
    "max",
    "argmin",
    "argmax",
    "std",
    "var",
    "median",
    "cumsum",
    "cumprod",
    "sort",
    "argsort"};
  reject_array_copy_with_dtype(function);
  // NumPy's own TypeError for these is raised by try_refused_operand_kind.
  const auto reject = [&function](kindt kind) {
    if (refusing_ufunc(function, kind))
      return;
    throw std::runtime_error(
      "TypeError: numpy." + function + "() over a " + numpy_kind_name(kind) +
      " array is not supported");
  };
  for (const auto &arg : call_.value("args", nlohmann::json::array()))
  {
    const std::string type = arg.value("_type", "");
    reject_narrow_float_mean(function, arg);
    const bool array =
      type == "Name" || type == "List" || type == "Call" || type == "Subscript";
    if (
      is_string_operand(arg) &&
      (!numpy_consumer_is_modelled(kindt::string, function) ||
       (function == "array" && type != "List")))
      reject(kindt::string);
    if (
      is_complex_operand(arg) &&
      (array ? !numpy_consumer_is_modelled(kindt::complex, function)
             : over_complex_numbers.count(function) != 0))
      reject(kindt::complex);
  }
}

// Whether the operand @p arg holds strings; see is_complex_operand.
bool numpy_call_expr::is_string_operand(const nlohmann::json &arg) const
{
  const std::string type = arg.value("_type", std::string());
  if (type == "Subscript")
    return is_string_operand(arg["value"]);
  if (type == "List")
    return numpy_string_width(arg).has_value();
  if (type == "Call")
  {
    const auto &args = arg.value("args", nlohmann::json::array());
    const auto dtype =
      numpy_dtype_from_name(constructor_dtype_name(arg, converter_.ast()));
    return (dtype && dtype->kind == numpy_dtypet::kindt::string) ||
           (arg["func"].value("attr", "") == "full" && args.size() > 1 &&
            is_numpy_string_literal(args[1])) ||
           std::any_of(
             args.begin(), args.end(), [this](const nlohmann::json &a) {
               return is_string_operand(a);
             });
  }
  if (type != "Name")
    return false;
  const symbolt *symbol = converter_.find_symbol(
    converter_.resolve_name_symbol_id(arg["id"].get<std::string>()));
  return symbol && type_utils::is_numpy_string_array(symbol->get_type());
}

// Whether the operand @p arg holds complex numbers: a name bound to a complex
// array, an item or slice of one, or a call over complex literals, complex
// operands or with a complex dtype=. Read from the AST and the symbol table,
// so the check converts nothing ahead of the call itself.
bool numpy_call_expr::is_complex_operand(const nlohmann::json &arg) const
{
  const std::string type = arg.value("_type", std::string());
  scalar_value scalar;
  if (type == "Subscript")
    return is_complex_operand(arg["value"]);
  if (type == "List")
    return has_complex_leaf(arg);
  if (type == "Call")
  {
    const auto &args = arg.value("args", nlohmann::json::array());
    const bool complex_arg =
      std::any_of(args.begin(), args.end(), [this](const nlohmann::json &a) {
        return is_complex_operand(a);
      });
    return complex_arg || is_numpy_complex_dtype(
                            constructor_dtype_name(arg, converter_.ast()));
  }
  if (type != "Name")
    return try_extract_scalar_constant(arg, scalar) && scalar.is_complex;
  const symbolt *symbol = converter_.find_symbol(
    converter_.resolve_name_symbol_id(arg["id"].get<std::string>()));
  if (!symbol)
    return false;
  const typet &storage = symbol->get_type();
  return type_utils::is_numpy_complex_array(storage) ||
         (storage.is_pointer() &&
          converter_.find_numpy_pointer_view_info(arg.value("id", "")) &&
          is_complex_type(type_utils::array_scalar_type(storage.subtype())));
}

// numpy.round(x, decimals): round half to even, for decimals zero or
// negative too. The fold must give the same double on every platform, so the
// scale is built by exact repeated multiplication (std::pow differs between
// libms) and half-to-even is decided with std::floor (std::nearbyint honours
// the ambient rounding mode).
static double numpy_round(double x, double decimals)
{
  const long long digits = static_cast<long long>(decimals);
  double pow10 = 1.0;
  for (long long i = 0; i < std::llabs(digits); ++i)
    pow10 *= 10.0;
  const double scaled = digits >= 0 ? x * pow10 : x / pow10;
  double r = std::floor(scaled);
  const double frac = scaled - r;
  if (frac > 0.5 || (frac == 0.5 && std::fmod(r, 2.0) != 0.0))
    r += 1.0;
  return digits >= 0 ? r / pow10 : r * pow10;
}

// The double a numpy binary function of two numbers folds to on the host;
// nullopt for one without a fold (a zero divisor keeps NumPy's runtime
// warning path).
static std::optional<double>
fold_double(const std::string &function, double left, double right)
{
  static const std::map<std::string, double (*)(double, double)> ops = {
    {"add", [](double a, double b) { return a + b; }},
    {"subtract", [](double a, double b) { return a - b; }},
    {"multiply", [](double a, double b) { return a * b; }},
    {"copysign", [](double a, double b) { return std::copysign(a, b); }},
    {"fmax", [](double a, double b) { return std::fmax(a, b); }},
    {"fmin", [](double a, double b) { return std::fmin(a, b); }},
    {"round", numpy_round}};
  if (function == "divide" && right != 0.0)
    return left / right;
  auto op = ops.find(function);
  if (op == ops.end())
    return std::nullopt;
  return op->second(left, right);
}

// The exact value of an integer numpy add, subtract, multiply or power;
// nullopt for any other function or a negative power.
static std::optional<BigInt>
fold_integer(const std::string &function, int64_t left, int64_t right)
{
  const BigInt a(left), b(right);
  if (function == "add")
    return a + b;
  if (function == "subtract")
    return a - b;
  if (function == "multiply")
    return a * b;
  BigInt power;
  if (function == "power" && try_exact_integer_power(left, right, power))
    return power;
  return std::nullopt;
}

// `value` wrapped to a `bits`-wide integer, as NumPy stores it.
static BigInt wrap_integer(BigInt value, std::size_t bits, bool is_unsigned)
{
  const BigInt modulus = BigInt::power2(bits);
  value = value % modulus;
  if (value < 0)
    value += modulus;
  if (!is_unsigned && value >= BigInt::power2(bits - 1))
    value -= modulus;
  return value;
}

void numpy_call_expr::report_integer_overflow()
{
  log_warning(
    "{}:{}: Integer overflow detected in {}() call. Consider using a larger "
    "integer type.",
    converter_.current_python_file,
    call_["end_lineno"].get<int>(),
    function_id_.get_function());
  emit_numpy_overflow_assertion(converter_, call_, function_id_);
}

// The type a scalar call with `dtype=` produces, recorded on the assigned
// name; empty without a dtype.
typet numpy_call_expr::scalar_dtype_result()
{
  if (!get_dtype_size() || !converter_.current_lhs)
    return typet();
  const typet t = get_typet_from_dtype();
  converter_.current_lhs->type() = t;
  converter_.update_symbol(*converter_.current_lhs);
  return t;
}

// The host fold of a scalar call with a dtype: integers exactly (an overflow
// of the dtype is reported and the value wrapped), floats in double.
std::optional<exprt> numpy_call_expr::fold_scalar_binary(
  const std::string &function,
  const numeric_value &lhs,
  const numeric_value &rhs,
  const typet &t)
{
  const std::string dtype = get_dtype();
  const std::size_t bits = get_dtype_size();
  const bool is_unsigned = !dtype.empty() && dtype[0] == 'u';
  if (is_numpy_integer_dtype(dtype))
  {
    const std::optional<BigInt> exact =
      lhs.is_int && rhs.is_int
        ? fold_integer(function, lhs.int_value, rhs.int_value)
        : std::nullopt;
    if (!exact)
      return std::nullopt;
    const BigInt wrapped = wrap_integer(*exact, bits, is_unsigned);
    if (wrapped != *exact)
      report_integer_overflow();
    exprt folded = from_integer(wrapped, t);
    folded.cformat(integer2string(wrapped));
    return folded;
  }
  if (function == "power")
    return bounded_math(converter_, call_)
      .binary(
        "pow",
        from_double(to_double(lhs), double_type()),
        from_double(to_double(rhs), double_type()),
        math_module::numpy);
  const std::optional<double> value =
    fold_double(function, to_double(lhs), to_double(rhs));
  if (!value)
    return std::nullopt;
  exprt folded = from_double(
    *value, is_floatbv_type(scalar_probe_type(t)) ? t : cached_double_type());
  folded.cformat(std::to_string(*value));
  return folded;
}

// The operation over the two literals, computed in 64 bits (or double) and
// then stored in the dtype: an integer dtype wraps, and is checked to hold
// the value when overflow checks are on, as the host fold reports it.
exprt numpy_call_expr::unfolded_scalar_binary(
  const std::string &function,
  const numeric_value &lhs,
  const numeric_value &rhs,
  const typet &t)
{
  nlohmann::json op =
    lhs.is_int && rhs.is_int
      ? create_binary_op(function, kConstant, lhs.int_value, rhs.int_value)
      : create_binary_op(function, kConstant, to_double(lhs), to_double(rhs));
  exprt wide = converter_.get_expr(op);
  if (t.id().empty())
    return wide;
  const type2tc kind = scalar_probe_type(t);
  if (is_floatbv_type(kind))
  {
    for (exprt &operand : wide.operands())
      operand = typecast_exprt(operand, t);
    wide.type() = t;
    return wide;
  }
  if (
    overflow_checks_enabled() &&
    !is_floatbv_type(python_expr::scalar_probe_type(wide.type())))
  {
    const std::size_t bits = get_dtype_size();
    const bool is_unsigned = is_unsignedbv_type(kind);
    const BigInt low = is_unsigned ? BigInt(0) : -BigInt::power2(bits - 1);
    const BigInt high =
      is_unsigned ? BigInt::power2(bits) - 1 : BigInt::power2(bits - 1) - 1;
    code_assertt fits(and_exprt(
      binary_relation_exprt(wide, ">=", from_integer(low, wide.type())),
      binary_relation_exprt(wide, "<=", from_integer(high, wide.type()))));
    fits.location() = converter_.get_location_from_decl(call_);
    fits.location().comment(
      "Integer overflow detected in " + function_id_.get_function() +
      "() call");
    converter_.add_instruction(fits);
  }
  return typecast_exprt(wide, t);
}

// A two-argument call on two number literals: folded on the host when
// folding is on, otherwise built as the operation over the literals.
// copysign/fmax/fmin/round have no operator to build, so they always fold.
exprt numpy_call_expr::scalar_binary_call(
  const std::string &function,
  bool allow_numpy_fold)
{
  const numeric_value lhs = extract_value(call_["args"][0]);
  const numeric_value rhs = extract_value(call_["args"][1]);
  const bool fold_only = function == "copysign" || function == "fmax" ||
                         function == "fmin" || function == "round";
  const typet t = scalar_dtype_result();
  if (allow_numpy_fold && (fold_only || !t.id().empty()))
    if (
      std::optional<exprt> folded =
        fold_scalar_binary(function, lhs, rhs, fold_only ? typet() : t))
      return *folded;
  if (fold_only)
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() is only supported on number "
      "literals with constant folding");
  // power of floats takes the bounded model either way, not the C pow model
  // `**` would reach.
  if (function == "power" && !(lhs.is_int && rhs.is_int))
    return bounded_math(converter_, call_)
      .binary(
        "pow",
        from_double(to_double(lhs), double_type()),
        from_double(to_double(rhs), double_type()),
        math_module::numpy);
  return unfolded_scalar_binary(function, lhs, rhs, t);
}

// NumPy 2's names for arcsin, arccos and arctan.
const std::string &numpy_call_expr::canonical_function()
{
  static const std::map<std::string, std::string> aliases = {
    {"asin", "arcsin"},
    {"acos", "arccos"},
    {"atan", "arctan"},
    {"asinh", "arcsinh"},
    {"acosh", "arccosh"},
    {"atanh", "arctanh"},
    {"atan2", "arctan2"}};
  const std::string &name = function_id_.get_function();
  // The bounded model has erf and erfc for math; NumPy has neither.
  if (name == "erf" || name == "erfc")
    throw std::runtime_error(
      "AttributeError: module 'numpy' has no attribute '" + name + "'");
  auto alias = aliases.find(name);
  if (alias != aliases.end())
    function_id_.set_function(alias->second);
  return function_id_.get_function();
}

// The dtype= of an inline `np.array(..., dtype=...)` or the like, read without
// converting the call.
static std::optional<numpy_dtypet>
inline_constructor_dtype(const nlohmann::json &arg, const nlohmann::json &ast)
{
  if (arg.value("_type", "") != "Call")
    return std::nullopt;
  for (const auto &kw : arg.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", "") == "dtype")
      return numpy_dtype_from_name(extract_numpy_dtype_name(kw["value"], ast));
  return std::nullopt;
}

// Stored narrower than the 64 bits the operational models and the list-based
// folds read; uint64 too, which they read as signed.
bool numpy_call_expr::is_narrow_operand(const nlohmann::json &arg) const
{
  auto dtype = inline_constructor_dtype(arg, converter_.ast());
  if (!dtype && arg.value("_type", "") != "Call")
    dtype = converter_.numpy_array_dtype(arg);
  if (
    !dtype ||
    (!dtype->is_integer() && dtype->kind != numpy_dtypet::kindt::floating))
    return false;
  return dtype->bits < 64 ||
         dtype->kind == numpy_dtypet::kindt::unsigned_integer;
}

bool numpy_call_expr::has_narrow_operand() const
{
  const auto &args = call_.value("args", nlohmann::json::array());
  const auto narrow = [this](const nlohmann::json &arg) {
    return is_narrow_operand(arg);
  };
  if (std::any_of(args.begin(), args.end(), narrow))
    return true;
  const nlohmann::json &func = call_["func"];
  return func.value("_type", "") == "Attribute" &&
         func["value"].value("_type", "") != "Call" &&
         !is_imported_numpy_module_alias(
           converter_.ast(), func["value"].value("id", "")) &&
         is_narrow_operand(func["value"]);
}

// A binary ufunc over a narrow operand, as its operator.
std::optional<exprt>
numpy_call_expr::narrow_ufunc_as_operator(const std::string &function)
{
  static const std::map<std::string, std::string> operators = {
    {"add", "Add"},
    {"subtract", "Sub"},
    {"multiply", "Mult"},
    {"divide", "Div"},
    {"true_divide", "Div"},
    {"floor_divide", "FloorDiv"},
    {"mod", "Mod"},
    {"remainder", "Mod"},
    {"power", "Pow"},
    {"bitwise_and", "BitAnd"},
    {"bitwise_or", "BitOr"},
    {"bitwise_xor", "BitXor"},
    {"left_shift", "LShift"},
    {"right_shift", "RShift"}};
  const auto op = operators.find(function);
  const auto &args = call_.value("args", nlohmann::json::array());
  if (
    op == operators.end() || args.size() != 2 ||
    !call_.value("keywords", nlohmann::json::array()).empty())
    return std::nullopt;
  nlohmann::json binop = call_;
  binop["_type"] = "BinOp";
  binop["left"] = args[0];
  binop["right"] = args[1];
  binop["op"] = {{"_type", op->second}};
  exprt result = converter_.get_expr(binop);
  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = result.type();
    converter_.update_symbol(*converter_.current_lhs);
  }
  return result;
}

// The literal folds read an inline constructor without its dtype, so a call
// yielding an array binds it to a name first; a reducer's value is unaffected.
std::optional<exprt> numpy_call_expr::call_with_narrow_constructors_bound(
  const std::string &function)
{
  static const std::set<std::string> yields_scalar = {
    "sum",
    "prod",
    "mean",
    "min",
    "max",
    "any",
    "all",
    "argmin",
    "argmax",
    "searchsorted",
    "trace"};
  if (yields_scalar.count(function) || converter_.in_rhs_type_probe_)
    return std::nullopt;
  nlohmann::json bound = call_;
  bool rebound = false;
  for (auto &arg : bound["args"])
    if (arg.value("_type", "") == "Call" && is_narrow_operand(arg))
    {
      if (!converter_.can_emit_operand_statement())
        throw std::runtime_error(
          "TypeError: a narrow numpy constructor called as an argument where "
          "nothing can be bound first is not supported");
      arg = converter_.bind_to_fresh_name(arg, "ESBMC_constructor_arg_");
      rebound = true;
    }
  if (!rebound)
    return std::nullopt;
  return converter_.get_expr(bound);
}

// The elements of a complex array or view, as subscripts of @p operand in C
// order; nullopt for a run-time layout.
std::optional<std::vector<nlohmann::json>>
numpy_call_expr::complex_element_nodes(const nlohmann::json &operand) const
{
  const exprt storage =
    converter_.numpy_param_as_array(converter_.get_expr(operand));
  std::vector<std::size_t> shape;
  if (storage.type().is_array())
  {
    const auto extents = type_handler_.get_array_type_shape(storage.type());
    shape.assign(extents.begin(), extents.end());
  }
  else if (operand.value("_type", "") == "Name")
  {
    const auto *info =
      converter_.find_numpy_pointer_view_info(operand.value("id", ""));
    if (!info || info->is_symbolic())
      return std::nullopt;
    shape.assign(info->shape.begin(), info->shape.end());
  }
  std::vector<nlohmann::json> nodes = {operand};
  for (const std::size_t extent : shape)
  {
    std::vector<nlohmann::json> next;
    for (const nlohmann::json &node : nodes)
      for (std::size_t i = 0; i < extent; ++i)
      {
        nlohmann::json index = {{"_type", "Constant"}, {"value", i}};
        nlohmann::json item = {
          {"_type", "Subscript"}, {"value", node}, {"slice", index}};
        converter_.copy_location_fields_from_decl(call_, item);
        converter_.copy_location_fields_from_decl(call_, item["slice"]);
        next.push_back(std::move(item));
      }
    nodes = std::move(next);
  }
  return nodes;
}

// any/all over complex elements, each read for its truth.
exprt numpy_call_expr::complex_truth_reduce(
  const std::string &function,
  const std::vector<nlohmann::json> &nodes)
{
  exprt result = gen_boolean(function == "all");
  for (const nlohmann::json &node : nodes)
  {
    const exprt truth =
      complex_to_bool_expr(promote_to_complex(converter_.get_expr(node)));
    result = function == "all" ? exprt(and_exprt(result, truth))
                               : exprt(or_exprt(result, truth));
  }
  return result;
}

// sum, prod and mean over complex elements, as the operators in turn.
exprt numpy_call_expr::complex_value_reduce(
  const std::string &function,
  const std::vector<nlohmann::json> &nodes)
{
  const auto located = [&](nlohmann::json node) {
    converter_.copy_location_fields_from_decl(call_, node);
    return node;
  };
  const auto binary =
    [&](const char *op, nlohmann::json left, nlohmann::json right) {
      return located(
        {{"_type", "BinOp"},
         {"left", std::move(left)},
         {"op", {{"_type", op}}},
         {"right", std::move(right)}});
    };
  nlohmann::json total = nodes.front();
  for (std::size_t i = 1; i < nodes.size(); ++i)
    total = binary(function == "prod" ? "Mult" : "Add", total, nodes[i]);
  if (function == "mean")
    total = binary(
      "Div", total, located({{"_type", "Constant"}, {"value", nodes.size()}}));
  return retype_current_lhs_and_return(converter_, converter_.get_expr(total));
}

// The complex array a reducer call reads; nullopt when it reads something else.
std::optional<nlohmann::json>
numpy_call_expr::complex_reducer_operand(const std::string &function) const
{
  const auto &args = call_.value("args", nlohmann::json::array());
  const nlohmann::json &func = call_["func"];
  const bool method = args.empty() && func.value("_type", "") == "Attribute";
  if (args.empty() && !method)
    return std::nullopt;
  const nlohmann::json &operand = method ? func["value"] : args[0];
  if (!is_complex_operand(operand))
    return std::nullopt;
  if (
    args.size() > 1 ||
    !call_.value("keywords", nlohmann::json::array()).empty())
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() over a complex array with axis or keywords is not supported");
  return operand;
}

// np.sum and the like over complex numbers; nullopt for any other call.
std::optional<exprt>
numpy_call_expr::try_complex_reducer(const std::string &function)
{
  static const std::set<std::string> reducers = {
    "sum", "prod", "mean", "any", "all"};
  if (reducers.count(function) == 0)
    return std::nullopt;
  std::optional<nlohmann::json> reduced = complex_reducer_operand(function);
  if (!reduced)
    return std::nullopt;
  nlohmann::json operand = std::move(*reduced);
  const bool logical = function == "any" || function == "all";
  if (converter_.in_rhs_type_probe_)
    return logical
             ? exprt(gen_boolean(false))
             : make_complex(gen_zero(double_type()), gen_zero(double_type()));
  if (operand.value("_type", "") == "Call")
    operand = converter_.bind_to_fresh_name(operand, "ESBMC_constructor_arg_");
  const auto nodes = complex_element_nodes(operand);
  if (!nodes || nodes->empty())
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() over this complex array is not supported");
  return logical ? complex_truth_reduce(function, *nodes)
                 : complex_value_reduce(function, *nodes);
}

// A call over a narrow operand: a function not known to read the element type
// rejects rather than misreading the storage.
std::optional<exprt>
numpy_call_expr::try_narrow_operand_call(const std::string &function)
{
  if (std::optional<exprt> reduced = try_complex_reducer(function))
    return reduced;
  if (function == "mean" || function == "sum")
    if (std::optional<exprt> reduced = try_narrow_float_reduce(function))
      return reduced;
  static const std::set<std::string> reads_element_type = {
    "array",        "asarray",      "copy",     "zeros_like", "ones_like",
    "empty_like",   "sum",          "prod",     "mean",       "min",
    "max",          "any",          "all",      "argmin",     "argmax",
    "sort",         "searchsorted", "ravel",    "flatten",    "reshape",
    "transpose",    "swapaxes",     "moveaxis", "squeeze",    "expand_dims",
    "broadcast_to", "tolist",       "nditer",   "shape",      "size",
    "ndim",         "astype",       "trace"};
  const auto &args = call_.value("args", nlohmann::json::array());
  const bool complex_array =
    std::any_of(args.begin(), args.end(), [this](const nlohmann::json &arg) {
      if (arg.value("_type", "") == "Call")
        return false;
      const auto dtype = converter_.numpy_array_dtype(arg);
      return dtype && dtype->kind == numpy_dtypet::kindt::complex;
    });
  if (complex_array)
    return narrow_ufunc_as_operator(function);
  if (!has_narrow_operand())
    return std::nullopt;
  if (std::optional<exprt> binop = narrow_ufunc_as_operator(function))
    return binop;
  if (reads_element_type.count(function) == 0)
    throw std::runtime_error(
      "TypeError: numpy." + function +
      "() over a dtype narrower than 64 bits is not supported");
  return call_with_narrow_constructors_bound(function);
}

// NumPy's TypeError for an operand dtype the ufunc has no loop for, raised
// where the call runs.
std::optional<exprt>
numpy_call_expr::try_refused_operand_kind(const std::string &function)
{
  using kindt = numpy_dtypet::kindt;
  for (const nlohmann::json &arg : call_.value("args", nlohmann::json::array()))
  {
    const std::optional<std::string> name =
      is_string_operand(arg)    ? refusing_ufunc(function, kindt::string)
      : is_complex_operand(arg) ? refusing_ufunc(function, kindt::complex)
                                : std::nullopt;
    if (!name)
      continue;
    raise_linalg(
      "TypeError",
      "ufunc '" + *name +
        "' not supported for the input types, and the inputs could not be "
        "safely coerced to any supported types according to the casting rule "
        "''safe''",
      true_exprt());
    const exprt *lhs = converter_.current_lhs;
    return nondet_value(
      lhs && lhs->type().is_array() ? lhs->type() : typet(double_type()),
      "$ufunc$");
  }
  return std::nullopt;
}

exprt numpy_call_expr::get()
{
  const std::string &function = canonical_function();
  reject_unmodelled_operands(function);

  if (std::optional<exprt> permuted = try_build_axis_permutation_view())
    return *permuted;
  if (std::optional<exprt> reshaped = try_build_shape_only_view())
    return *reshaped;

  const bool allow_numpy_fold = numpy_constant_folding_enabled();
  reject_symbolic_transpose_axes(function, call_);
  reject_unsupported_transpose_axes_rank(function);

  if (
    static const std::set<std::string> reductions =
      {"sum", "mean", "min", "max", "any", "all", "argmin", "argmax"};
    reductions.count(function) && call_["args"].size() == 1 &&
    !(call_.contains("keywords") && !call_["keywords"].empty()))
    if (
      std::optional<exprt> runtime_result =
        python_list(converter_, call_)
          .try_reduce_symbolic_view(function, call_["args"][0]))
      return *runtime_result;

  if (std::optional<exprt> early = try_early_result(function))
    return *early;

  static const std::set<std::string> reducer_and_arange_functions = {
    "sum", "prod", "min", "max", "mean", "argmin", "argmax", "arange"};
  if (reducer_and_arange_functions.count(function))
  {
    if (std::optional<exprt> descriptor = try_reduce_descriptor_call(function))
      return *descriptor;

    auto resolve_var = [this](nlohmann::json &var) {
      if (var["_type"] == "Name")
      {
        // See create_expr_from_call()'s own resolve_var for why var is not
        // overwritten until decl is confirmed to have a real declaration
        // (a function parameter has none).
        nlohmann::json decl = json_utils::find_var_decl(
          var["id"], converter_.current_function_name(), converter_.ast());
        if (!decl.contains("value") || !decl["value"].is_object())
          return;
        var = std::move(decl);
        if (var["value"]["_type"] == "Call")
        {
          // `y = make()` where make() is a pure user function returning a
          // numpy array: inline it the same way a reducer's own nested-call
          // argument is (try_inline_pure_call_arg) before falling back to
          // the arange/constructor/first-argument heuristics below.
          nlohmann::json call_value = try_inline_pure_call_arg(var["value"]);
          if (auto numpy_call = try_build_numpy_arange_list(call_value))
          {
            var = std::move(*numpy_call);
            return;
          }
          if (
            std::optional<nlohmann::json> materialized =
              materialize_numpy_constructor_array(call_value, converter_.ast()))
          {
            var = std::move(*materialized);
            return;
          }
          if (is_numpy_constructor_call_by_name(call_value))
          {
            var = call_value;
            return;
          }
          if (call_value.contains("args") && !call_value["args"].empty())
            var = call_value["args"][0];
          else
            var = call_value;
        }
        else
          var = var["value"];
      }
    };
    if (function == "arange")
      return get_arange_expr();

    nlohmann::json arg = try_inline_pure_call_arg(call_["args"][0]);
    resolve_var(arg);
    materialize_inline_numpy_constructor_call(arg, converter_.ast());
    resolve_literal_numpy_row_or_col_view(arg, converter_);

    if (
      std::optional<exprt> axis_result =
        try_argmin_argmax_axis_result(function, arg))
      return *axis_result;

    reject_unsupported_flattened_reducer_keywords(function);

    std::vector<numeric_value> values_1d;
    std::vector<std::vector<numeric_value>> values_2d;
    std::vector<numeric_value> values;
    if (try_extract_numeric_1d_list(arg, values_1d))
      values = values_1d;
    else if (try_extract_numeric_2d_list(arg, values_2d))
    {
      for (const auto &row : values_2d)
        values.insert(values.end(), row.begin(), row.end());
    }
    else
    {
      numeric_value scalar;
      if (!try_extract_numeric_constant(arg, scalar))
        throw std::runtime_error(
          "TypeError: numpy." + function +
          "() currently supports constant numeric inputs only");
      values.push_back(scalar);
    }

    if (values.empty())
      return empty_reducer_identity_result(function);

    if (function == "argmin" || function == "argmax")
    {
      std::size_t best_idx = 0;
      double best = to_double(values[0]);
      for (std::size_t i = 1; i < values.size(); ++i)
      {
        const double current = to_double(values[i]);
        if (
          (function == "argmin" && current < best) ||
          (function == "argmax" && current > best))
        {
          best = current;
          best_idx = i;
        }
      }
      nlohmann::json out;
      out["_type"] = "Constant";
      out["value"] = static_cast<int64_t>(best_idx);
      return converter_.get_expr(out);
    }

    double accum = 0.0;
    bool first_value = true;
    bool any_float = false;
    for (const auto &value : values)
    {
      const double current = to_double(value);
      any_float = any_float || !value.is_int;
      if (function == "sum" || function == "mean")
        accum += current;
      else if (function == "prod")
      {
        if (first_value)
          accum = 1.0;
        accum *= current;
      }
      else if (function == "min")
      {
        if (first_value)
          accum = current;
        else
          accum = std::min(accum, current);
      }
      else if (function == "max")
      {
        if (first_value)
          accum = current;
        else
          accum = std::max(accum, current);
      }
      first_value = false;
    }

    nlohmann::json out;
    out["_type"] = "Constant";
    if (function == "mean" || any_float)
      out["value"] = (function == "mean")
                       ? accum / static_cast<double>(values.size())
                       : accum;
    else
      out["value"] = static_cast<int64_t>(std::llround(accum));
    return converter_.get_expr(out);
  }

  if (function == "std" || function == "var")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy." + function + "() missing argument");

    if (call_.contains("keywords") && !call_["keywords"].empty())
      throw std::runtime_error(
        "TypeError: numpy." + function +
        "() does not support axis, ddof, keepdims, where, out or dtype "
        "arguments yet");

    auto resolve_var = [this](nlohmann::json &var) {
      if (var["_type"] == "Name")
      {
        // See create_expr_from_call()'s own resolve_var for why var is not
        // overwritten until decl is confirmed to have a real declaration
        // (a function parameter has none).
        nlohmann::json decl = json_utils::find_var_decl(
          var["id"], converter_.current_function_name(), converter_.ast());
        if (!decl.contains("value") || !decl["value"].is_object())
          return;
        var = std::move(decl);
        if (var["value"]["_type"] == "Call")
        {
          if (
            std::optional<nlohmann::json> materialized =
              materialize_numpy_constructor_array(
                var["value"], converter_.ast()))
            var = std::move(*materialized);
          else if (is_numpy_constructor_call_by_name(var["value"]))
            var = var["value"];
          else if (
            var["value"].contains("args") && !var["value"]["args"].empty())
            var = var["value"]["args"][0];
          else
            var = var["value"];
        }
        else
          var = var["value"];
      }
    };

    nlohmann::json arg = call_["args"][0];
    resolve_var(arg);

    std::vector<numeric_value> values_1d;
    std::vector<std::vector<numeric_value>> values_2d;
    std::vector<numeric_value> values;
    if (try_extract_numeric_1d_list(arg, values_1d))
      values = values_1d;
    else if (try_extract_numeric_2d_list(arg, values_2d))
    {
      for (const auto &row : values_2d)
        values.insert(values.end(), row.begin(), row.end());
    }
    else
    {
      numeric_value scalar;
      if (!try_extract_numeric_constant(arg, scalar))
        throw std::runtime_error(
          "TypeError: numpy." + function +
          "() currently supports constant numeric inputs only");
      values.push_back(scalar);
    }

    if (values.empty())
      throw std::runtime_error(
        "ValueError: numpy." + function + "() arg is an empty sequence");

    double mean = 0.0;
    for (const auto &value : values)
      mean += to_double(value);
    mean /= static_cast<double>(values.size());

    double sq_dev_sum = 0.0;
    for (const auto &value : values)
    {
      const double dev = to_double(value) - mean;
      sq_dev_sum += dev * dev;
    }
    const double variance = sq_dev_sum / static_cast<double>(values.size());

    nlohmann::json out;
    out["_type"] = "Constant";
    out["value"] = (function == "var") ? variance : std::sqrt(variance);
    return converter_.get_expr(out);
  }

  if (
    function == "greater" || function == "less" ||
    function == "greater_equal" || function == "less_equal" ||
    function == "equal" || function == "not_equal" ||
    function == "logical_and" || function == "logical_or" ||
    function == "logical_not" || function == "where" || function == "full" ||
    function == "eye" || function == "identity" || function == "linspace")
  {
    auto resolve_var = [this](nlohmann::json &var) {
      if (var["_type"] == "Name")
      {
        // find_var_decl() below returns the first textual assignment to
        // this name, not the one that actually reaches this use site. A
        // reassigned name is left as-is (var stays the unresolved Name)
        // rather than risk resolving a stale declaration -- the caller's
        // own scalar/list extraction then raises an explicit diagnostic on
        // it, exactly as it already does for any other unresolvable
        // operand.
        if (
          json_utils::has_multiple_assignments_in_scope(
            var["id"].get<std::string>(),
            converter_.current_function_name(),
            converter_.ast()))
          return;
        // See create_expr_from_call()'s own resolve_var for why var is not
        // overwritten until decl is confirmed to have a real declaration
        // (a function parameter has none).
        nlohmann::json decl = json_utils::find_var_decl(
          var["id"], converter_.current_function_name(), converter_.ast());
        if (!decl.contains("value") || !decl["value"].is_object())
          return;
        var = std::move(decl);
        if (var["value"]["_type"] == "Call")
        {
          if (auto numpy_call = try_build_numpy_arange_list(var["value"]))
          {
            var = std::move(*numpy_call);
            return;
          }
          if (
            std::optional<nlohmann::json> materialized =
              materialize_numpy_constructor_array(
                var["value"], converter_.ast()))
          {
            var = std::move(*materialized);
            return;
          }
          if (is_numpy_constructor_call_by_name(var["value"]))
          {
            var = var["value"];
            return;
          }
          if (is_numpy_logical_comparison_call(var["value"], converter_.ast()))
          {
            if (
              std::optional<nlohmann::json> evaluated =
                evaluate_numpy_logical_call(var["value"], converter_, 0))
            {
              var = std::move(*evaluated);
              return;
            }
            // Recognized comparison/logical call shape but not evaluable
            // (e.g. a wrong argument count): leave the call itself
            // unresolved -- NOT the args[0] fallback below, which would
            // silently misread its argument as if it were the call's
            // actual (unevaluated) result, the exact bug this whole fix
            // closes -- so the caller's own extraction raises its own
            // diagnostic instead of a misleading chaining-depth error.
            var = var["value"];
            return;
          }
          if (var["value"].contains("args") && !var["value"]["args"].empty())
            var = var["value"]["args"][0];
          else
            var = var["value"];
        }
        else
          var = var["value"];
      }
    };

    auto to_list_expr = [this](const nlohmann::json &node) {
      const bool old_build_static_lists = converter_.build_static_lists;
      converter_.build_static_lists = false;
      exprt expr = converter_.get_expr(node);
      converter_.build_static_lists = old_build_static_lists;
      return expr;
    };

    auto to_expr = [this](const nlohmann::json &node) {
      return converter_.get_expr(node);
    };

    // A non-empty literal bound to a name becomes a static array, like
    // np.array of it, so its slices are views. Used in place it stays a
    // list, which compares with a list literal.
    auto to_array_expr = [this](const nlohmann::json &node) {
      return literal_constructor_expr(node);
    };

    auto get_arg = [&](std::size_t index) {
      nlohmann::json arg = call_["args"][index];
      resolve_var(arg);
      materialize_inline_numpy_constructor_call(arg, converter_.ast());
      if (
        arg.value("_type", std::string()) == "Call" &&
        is_numpy_logical_comparison_call(arg, converter_.ast()))
      {
        if (
          std::optional<nlohmann::json> evaluated =
            evaluate_numpy_logical_call(arg, converter_, 0))
          arg = std::move(*evaluated);
        // else: recognized shape but not evaluable (e.g. a wrong argument
        // count) -- leave arg unresolved so the caller's own scalar/list
        // extraction raises its own diagnostic for that failure.
      }
      return arg;
    };

    auto make_list = [](const std::vector<nlohmann::json> &elts) {
      nlohmann::json out;
      out["_type"] = "List";
      out["elts"] = elts;
      return out;
    };

    if (
      function == "greater" || function == "less" ||
      function == "greater_equal" || function == "less_equal" ||
      function == "equal" || function == "not_equal")
    {
      auto lhs = get_arg(0);
      auto rhs = get_arg(1);
      const nlohmann::json result = numpy_broadcast_binary(
        lhs, rhs, [&](const nlohmann::json &a, const nlohmann::json &b) {
          return numpy_compare_scalar(function, a, b);
        });
      return result.value("_type", std::string()) == "List"
               ? to_list_expr(result)
               : to_expr(result);
    }

    if (function == "logical_and" || function == "logical_or")
    {
      auto lhs = get_arg(0);
      auto rhs = get_arg(1);
      const nlohmann::json result = numpy_broadcast_binary(
        lhs, rhs, [&](const nlohmann::json &a, const nlohmann::json &b) {
          const bool l = numpy_logical_as_bool(a);
          const bool r = numpy_logical_as_bool(b);
          return make_bool_constant_node(
            function == "logical_and" ? (l && r) : (l || r));
        });
      return result.value("_type", std::string()) == "List"
               ? to_list_expr(result)
               : to_expr(result);
    }

    if (function == "logical_not")
    {
      auto arg = get_arg(0);
      if (arg.contains("elts") && arg["elts"].is_array())
      {
        std::vector<nlohmann::json> out_elts;
        for (const auto &item : arg["elts"])
          out_elts.push_back(
            make_bool_constant_node(!numpy_logical_as_bool(item)));
        return to_list_expr(make_list_node(out_elts));
      }
      return to_expr(make_bool_constant_node(!numpy_logical_as_bool(arg)));
    }

    if (function == "where")
    {
      auto cond = get_arg(0);
      auto x = get_arg(1);
      auto y = get_arg(2);
      const nlohmann::json result = numpy_where_select(cond, x, y);
      return result.value("_type", std::string()) == "List"
               ? to_list_expr(result)
               : to_expr(result);
    }

    auto parse_shape = [&](const nlohmann::json &shape_node) {
      std::vector<std::size_t> dims;
      if (
        shape_node.is_object() && shape_node.contains("_type") &&
        shape_node["_type"] == "Constant" && shape_node.contains("value") &&
        shape_node["value"].is_number_integer())
      {
        dims.push_back(shape_node["value"].get<std::size_t>());
        return dims;
      }
      if (
        shape_node.is_object() && shape_node.contains("_type") &&
        (shape_node["_type"] == "Tuple" || shape_node["_type"] == "List") &&
        shape_node.contains("elts") && shape_node["elts"].is_array())
      {
        for (const auto &elem : shape_node["elts"])
        {
          if (
            !elem.is_object() || !elem.contains("_type") ||
            elem["_type"] != "Constant" || !elem.contains("value") ||
            !elem["value"].is_number_integer())
          {
            dims.clear();
            return dims;
          }
          dims.push_back(elem["value"].get<std::size_t>());
        }
      }
      return dims;
    };

    if (function == "full")
    {
      auto shape = get_arg(0);
      auto fill = get_arg(1);
      auto dims = parse_shape(shape);
      if (!dims.empty() && !is_literal_full_fill(fill))
        return full_of_runtime_fill(dims);
      reject_array_full_fill(fill);
      if (dims.empty())
      {
        // Try symbolic 1-D shape: evaluate the size expression at runtime.
        bool pushed = false;
        if (shape.contains("_type"))
        {
          try
          {
            dims.push_back(shape["value"].get<std::size_t>());
            pushed = true;
          }
          catch (const std::exception &)
          {
          }
        }
        if (!pushed)
        {
          try
          {
            // A type probe only needs the result type; the size, which may
            // call a function, is evaluated by the real conversion alone.
            if (converter_.in_rhs_type_probe_)
              return gen_zero(converter_.get_type_handler().get_list_type());
            exprt size_expr = converter_.get_expr(call_["args"][0]);
            if (is_bv_type(python_expr::scalar_probe_type(size_expr.type())))
            {
              exprt fill_expr = converter_.get_expr(call_["args"][1]);
              typet elem_type = fill_expr.type();
              nlohmann::json dummy;
              dummy["_type"] = "List";
              dummy["elts"] = nlohmann::json::array();
              converter_.copy_location_fields_from_decl(call_, dummy);
              python_list lb(converter_, dummy);
              return lb.build_symbolic_fill_list(
                full_size_temporary(size_expr), fill_expr, elem_type);
            }
          }
          catch (const std::exception &)
          {
          }
          throw std::runtime_error(
            "TypeError: numpy.full() shape argument must be an integer");
        }
      }
      if (dims.size() == 1)
      {
        std::vector<nlohmann::json> elts;
        for (std::size_t i = 0; i < dims[0]; ++i)
          elts.push_back(fill);
        return to_array_expr(apply_constructor_dtype(make_list(elts)));
      }
      if (dims.size() == 2)
      {
        std::vector<nlohmann::json> rows;
        for (std::size_t i = 0; i < dims[0]; ++i)
        {
          std::vector<nlohmann::json> row;
          for (std::size_t j = 0; j < dims[1]; ++j)
            row.push_back(fill);
          rows.push_back(make_list(row));
        }
        return to_array_expr(apply_constructor_dtype(make_list(rows)));
      }
      throw std::runtime_error(
        "TypeError: numpy.full() currently supports up to 2D shapes");
    }

    if (function == "eye" || function == "identity")
    {
      reject_invalid_eye_identity_args(function);
      auto n = get_arg(0);
      auto m = eye_column_arg_or_default(function, n);
      resolve_var(m);
      return to_array_expr(apply_constructor_dtype(
        eye_literal(function, eye_dimension(n), eye_dimension(m))));
    }

    if (function == "linspace")
    {
      const nlohmann::json points = linspace_literal(
        get_arg(0),
        get_arg(1),
        call_["args"].size() == 3 ? get_arg(2) : nlohmann::json());
      if (points["elts"].empty())
        return to_list_expr(points);
      return to_array_expr(apply_constructor_dtype(points));
    }
  }

  if (std::optional<exprt> copied = try_materialize_descriptor_copy_call())
    return *copied;

  // Create array from numpy.array()
  if (function == "array")
  {
    nlohmann::json array_arg = call_["args"][0];
    if (
      std::optional<exprt> copied =
        try_materialize_descriptor_array_call(array_arg))
      return *copied;

    const std::string dtype = get_dtype();
    if (!dtype.empty())
      array_arg = cast_numpy_literal_to_dtype(array_arg, dtype);

    int array_dims = type_handler_.get_array_dimensions(array_arg);
    if (array_dims > 8)
    {
      throw std::runtime_error(
        "ESBMC does not support arrays with more than 8 dimensions. Found " +
        std::to_string(array_dims) + "D array creation.");
    }

    typet size = type_handler_.get_typet(array_arg["elts"]);
    return typed_static_array(array_arg, size);
  }

  static const std::unordered_map<std::string, float> array_creation_funcs = {
    {"zeros", 0.0}, {"ones", 1.0}};

  if (
    function == "empty_like" || function == "zeros_like" ||
    function == "ones_like" || function == "full_like")
  {
    if (
      call_["args"].empty() || call_["args"].size() > 2 ||
      (function != "full_like" && call_["args"].size() != 1))
    {
      throw std::runtime_error(
        "TypeError: numpy." + function + "() expects " +
        (function == "full_like" ? "1 or 2 arguments" : "1 argument"));
    }

    std::optional<nlohmann::json> fill_kwarg;
    if (call_.contains("keywords"))
    {
      for (const auto &kw : call_["keywords"])
      {
        if (kw["_type"] != "keyword" || kw["arg"].is_null())
          continue;
        const std::string arg = kw["arg"].get<std::string>();
        if (function == "full_like" && arg == "fill_value")
        {
          fill_kwarg = kw["value"];
          continue;
        }
        if (arg == "dtype")
          continue;
        throw std::runtime_error(
          "TypeError: numpy." + function + "() keyword '" + arg +
          "' is not supported");
      }
    }

    if (
      function == "full_like" &&
      ((call_["args"].size() == 2) == fill_kwarg.has_value()))
    {
      throw std::runtime_error(
        "TypeError: numpy.full_like() expects exactly one fill_value");
    }

    exprt base_expr = converter_.get_expr(call_["args"][0]);
    typet base_type = base_expr.type();
    if (base_type.is_pointer() && base_type.subtype().is_array())
      base_type = base_type.subtype();
    if (!base_type.is_array())
      throw std::runtime_error(
        "TypeError: numpy." + function + "() requires a numpy array input");

    std::vector<int> shape = type_handler_.get_array_type_shape(base_type);
    if (shape.empty())
      throw std::runtime_error(
        "TypeError: numpy." + function + "() requires a concrete array shape");

    std::vector<long long> dims(shape.begin(), shape.end());
    validate_ndarray_shape(dims);

    typet elem_type = resolve_like_element_type(base_type);

    exprt expr;
    if (function == "empty_like")
    {
      expr = make_nondet_ndarray(
        type_handler_,
        elem_type,
        dims,
        0,
        converter_.get_location_from_decl(call_));
    }
    else
    {
      exprt fill = gen_zero(elem_type);
      if (function == "ones_like")
        fill = make_numpy_one(elem_type);
      else if (function == "full_like")
        fill = converter_.get_expr(
          fill_kwarg.has_value() ? *fill_kwarg : call_["args"][1]);

      expr = make_filled_ndarray(type_handler_, elem_type, dims, 0, fill);
    }

    if (converter_.current_lhs)
    {
      converter_.current_lhs->type() = expr.type();
      converter_.update_symbol(*converter_.current_lhs);
    }
    return expr;
  }

  if (function == "empty")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy.empty() expects a shape argument");

    const std::string dtype = get_dtype();
    if (is_numpy_complex_dtype(dtype))
      throw std::runtime_error(
        "TypeError: complex dtype is not supported in NumPy constructors yet");

    typet elem_type =
      dtype.empty() ? cached_double_type() : get_typet_from_dtype();
    if (elem_type.is_nil() || elem_type.id().empty())
      get_dtype_size();

    nlohmann::json shape_arg = call_["args"][0];
    if (
      shape_arg.is_object() && shape_arg.contains("_type") &&
      shape_arg["_type"] == "Name")
    {
      nlohmann::json resolved = json_utils::find_var_decl(
        shape_arg["id"], converter_.current_function_name(), converter_.ast());
      if (
        resolved.contains("value") && resolved["value"].is_object() &&
        resolved["value"].contains("_type"))
      {
        shape_arg = resolved["value"];
      }
    }

    std::vector<long long> dims;
    const std::string arg_type = shape_arg["_type"];
    if (arg_type == "Constant" || arg_type == "UnaryOp")
    {
      numeric_value shape_numeric;
      if (
        try_extract_numeric_constant(shape_arg, shape_numeric) &&
        shape_numeric.is_int)
      {
        dims.push_back(shape_numeric.int_value);
      }
    }
    else if (arg_type == "Tuple" || arg_type == "List")
    {
      const auto &elts = shape_arg["elts"];
      if (elts.empty())
        throw std::runtime_error(
          "TypeError: empty() shape tuple must be non-empty");
      if (elts.size() > 8)
        throw std::runtime_error(
          "ESBMC does not support arrays with more than 8 dimensions. Found " +
          std::to_string(elts.size()) + "D array creation in empty().");

      for (const auto &e : elts)
      {
        numeric_value dim;
        if (!try_extract_numeric_constant(e, dim) || !dim.is_int)
        {
          dims.clear();
          break;
        }
        dims.push_back(dim.int_value);
      }
    }

    if (dims.empty())
      throw std::runtime_error(
        "TypeError: empty() argument must be int or tuple of ints");

    validate_ndarray_shape(dims);
    exprt expr = make_nondet_ndarray(
      type_handler_,
      elem_type,
      dims,
      0,
      converter_.get_location_from_decl(call_));
    if (converter_.current_lhs)
    {
      converter_.current_lhs->type() = expr.type();
      converter_.update_symbol(*converter_.current_lhs);
    }
    return expr;
  }

  // Create array from numpy.zeros() or numpy.ones()
  auto it = array_creation_funcs.find(function);
  if (it != array_creation_funcs.end())
  {
    const scalar_value fill = make_real_scalar(it->second);
    const std::string dtype = get_dtype();
    const nlohmann::json fill_value = make_numpy_typed_constant(fill, dtype);
    nlohmann::json shape_arg = call_["args"][0];

    // Resolve variable references for shape arguments
    if (
      shape_arg.is_object() && shape_arg.contains("_type") &&
      shape_arg["_type"] == "Name")
    {
      nlohmann::json resolved = json_utils::find_var_decl(
        shape_arg["id"], converter_.current_function_name(), converter_.ast());
      if (
        resolved.contains("value") && resolved["value"].is_object() &&
        resolved["value"].contains("_type") &&
        resolved["value"]["_type"] == "Constant")
      {
        shape_arg = resolved["value"];
      }
    }

    const std::string arg_type = shape_arg["_type"];

    if (arg_type == "Constant" || arg_type == "UnaryOp")
    {
      // np.zeros(n) or np.ones(n) — 1D. try_extract_numeric_constant also
      // resolves a negative literal (UnaryOp USub over a Constant), so the
      // shape can be validated (ADR: negative dimensions are rejected, not
      // silently truncated to an empty array) before building the list.
      numeric_value shape_numeric;
      if (
        try_extract_numeric_constant(shape_arg, shape_numeric) &&
        shape_numeric.is_int)
      {
        validate_ndarray_shape({shape_numeric.int_value});
        if (shape_numeric.int_value > std::numeric_limits<int>::max())
          throw std::runtime_error(
            "ValueError: array size overflows during creation");
        auto list =
          create_list(static_cast<int>(shape_numeric.int_value), fill_value);
        return with_element_type(list, [&](const nlohmann::json &literal) {
          return converter_.get_expr(literal);
        });
      }
    }

    if (arg_type == "Tuple")
    {
      const auto &elts = shape_arg["elts"];
      const std::size_t ndim = elts.size();
      if (ndim == 0)
      {
        throw std::runtime_error(
          "TypeError: " + function + "() shape tuple must be non-empty");
      }
      if (ndim > 8)
        throw std::runtime_error(
          "ESBMC does not support arrays with more than 8 dimensions. "
          "Found " +
          std::to_string(ndim) + "D array creation in " + function + "().");

      const std::vector<int> dims = literal_shape_dims(elts, function);

      // Build nested list recursively: create_nd_fill(dims, dim_idx, fill)
      std::function<nlohmann::json(std::size_t)> create_nd_fill =
        [&](std::size_t dim_idx) -> nlohmann::json {
        if (dim_idx == dims.size() - 1)
          return create_list(dims[dim_idx], fill_value);
        nlohmann::json list;
        list["_type"] = "List";
        list["elts"] = nlohmann::json::array();
        for (int i = 0; i < dims[dim_idx]; ++i)
          list["elts"].push_back(create_nd_fill(dim_idx + 1));
        return list;
      };

      const nlohmann::json list = create_nd_fill(0);
      return with_element_type(list, [&](const nlohmann::json &literal) {
        return converter_.get_expr(literal);
      });
    }

    // Symbolic 1-D shape: try to evaluate the size expression at runtime,
    // then construct the list via a bounded while-loop so the model checker
    // can unwind up to its --unwind limit. Complex/unsupported symbolic shapes
    // (tuples, multi-dimensional) are still rejected explicitly.
    if (
      shape_arg.value("_type", std::string()) == "Name" ||
      shape_arg.value("_type", std::string()) == "Call" ||
      shape_arg.value("_type", std::string()) == "BinOp")
    {
      try
      {
        exprt size_expr = converter_.get_expr(shape_arg);
        if (!is_bv_type(python_expr::scalar_probe_type(size_expr.type())))
          throw std::runtime_error("");

        // Determine fill value and its type from the fill constant + dtype.
        typet elem_type;
        exprt fill_expr;
        if (fill_value.value("value", 0.0) == 0.0 && dtype.empty())
        {
          elem_type = converter_.get_type_handler().get_typet(
            std::string("int"), static_cast<size_t>(0));
          nlohmann::json zero_const;
          zero_const["_type"] = "Constant";
          zero_const["value"] = 0;
          fill_expr = converter_.get_expr(zero_const);
        }
        else
        {
          fill_expr = converter_.get_expr(fill_value);
          elem_type = fill_expr.type();
        }

        nlohmann::json dummy_node;
        dummy_node["_type"] = "List";
        dummy_node["elts"] = nlohmann::json::array();
        converter_.copy_location_fields_from_decl(call_, dummy_node);
        python_list list_builder(converter_, dummy_node);
        return list_builder.build_symbolic_fill_list(
          size_expr, fill_expr, elem_type);
      }
      catch (const std::exception &)
      {
        // Fall through to the explicit rejection error below.
      }
    }

    throw std::runtime_error(
      "TypeError: " + function + "() argument must be int or tuple of ints");
  }

  auto resolve_numpy_var = [this](nlohmann::json &var) {
    if (var.contains("_type") && var["_type"] == "Name")
    {
      var = json_utils::find_var_decl(
        var["id"], converter_.current_function_name(), converter_.ast());
      if (!var.contains("value") || !var["value"].is_object())
        return;
      if (var["value"]["_type"] == "Call")
      {
        // `y = make()` where make() is a pure, zero/param user function
        // that itself returns a numpy array (e.g. `def make(): return
        // np.array(...)`): not a direct numpy constructor call, so inline
        // it the same way a reducer's own nested-call argument is (see
        // try_inline_pure_call_arg) before falling back to the generic
        // "first argument" heuristic below.
        nlohmann::json call_value = try_inline_pure_call_arg(var["value"]);
        if (
          std::optional<nlohmann::json> materialized =
            materialize_numpy_constructor_array(call_value, converter_.ast()))
          var = std::move(*materialized);
        else if (is_numpy_constructor_call_by_name(call_value))
          var = call_value;
        else if (call_value.contains("args") && !call_value["args"].empty())
          var = call_value["args"][0];
        else
          var = call_value;
      }
      else
      {
        var = var["value"];
      }
    }
  };

  if (function == "median")
  {
    if (call_["args"].size() != 1)
      throw std::runtime_error(
        "TypeError: numpy.median() expects 1 positional argument");

    bool flatten = false;
    if (call_.contains("keywords"))
    {
      for (const auto &kw : call_["keywords"])
      {
        if (kw["_type"] != "keyword" || kw["arg"].is_null())
          continue;

        const std::string arg = kw["arg"].get<std::string>();
        if (arg == "axis")
        {
          if (!is_json_none_literal(kw["value"]))
            throw std::runtime_error(
              "TypeError: numpy.median() axis is not supported");
          flatten = true;
          continue;
        }

        throw std::runtime_error(
          "TypeError: numpy.median() keyword '" + arg + "' is not supported");
      }
    }

    nlohmann::json arr_arg = call_["args"][0];
    if (!resolve_literal_numpy_row_or_col_view(arr_arg, converter_))
      arr_arg = resolve_literal_numpy_array_input(arr_arg, function, true);

    std::vector<std::size_t> shape;
    if (!get_literal_shape(arr_arg, shape))
      throw std::runtime_error(
        "TypeError: numpy.median() array must contain finite numeric values");

    std::vector<nlohmann::json> elements;
    if (shape.size() == 1)
      elements = arr_arg["elts"].get<std::vector<nlohmann::json>>();
    else if (shape.size() == 2 && flatten)
      flatten_json_list(arr_arg, elements);
    else
      throw std::runtime_error(
        "TypeError: numpy.median() axis is not supported");

    nlohmann::json result;
    result["_type"] = "Constant";
    result["value"] = median_of_numeric_elements(
      std::move(elements),
      "TypeError: numpy.median() array must contain finite numeric values");
    return converter_.get_expr(result);
  }

  if (function == "percentile")
  {
    if (call_["args"].size() != 2)
      throw std::runtime_error(
        "TypeError: numpy.percentile() expects array and q arguments");

    if (call_.contains("keywords"))
    {
      for (const auto &kw : call_["keywords"])
      {
        if (kw["_type"] != "keyword" || kw["arg"].is_null())
          continue;

        throw std::runtime_error(
          "TypeError: numpy.percentile() keyword '" +
          kw["arg"].get<std::string>() + "' is not supported");
      }
    }

    numeric_value q_value;
    if (
      !try_extract_numeric_constant(call_["args"][1], q_value) ||
      !is_finite_numeric_value(q_value))
      throw std::runtime_error(
        "TypeError: numpy.percentile() q must be a concrete scalar");

    const double q = to_double(q_value);
    if (q < 0.0 || q > 100.0)
      throw std::runtime_error(
        "ValueError: numpy.percentile() q must be in [0, 100]");

    nlohmann::json arr_arg =
      resolve_literal_numpy_array_input(call_["args"][0], function, true);

    std::vector<std::size_t> shape;
    if (!get_literal_shape(arr_arg, shape))
      throw std::runtime_error(
        "TypeError: numpy.percentile() array must contain finite numeric "
        "values");

    if (shape.size() != 1)
      throw std::runtime_error(
        "TypeError: numpy.percentile() currently supports only 1-D arrays");

    nlohmann::json result;
    result["_type"] = "Constant";
    result["value"] = percentile_of_numeric_elements(
      arr_arg["elts"].get<std::vector<nlohmann::json>>(),
      q,
      "TypeError: numpy.percentile() array must contain finite numeric "
      "values");
    return converter_.get_expr(result);
  }

  if (function == "unique")
  {
    if (call_["args"].size() != 1)
      throw std::runtime_error(
        "TypeError: numpy.unique() expects 1 positional argument");

    if (call_.contains("keywords"))
    {
      for (const auto &kw : call_["keywords"])
      {
        if (kw["_type"] != "keyword" || kw["arg"].is_null())
          continue;

        const std::string arg = kw["arg"].get<std::string>();
        throw std::runtime_error(
          "TypeError: numpy.unique() keyword '" + arg + "' is not supported");
      }
    }

    nlohmann::json arr_arg =
      resolve_literal_numpy_array_input(call_["args"][0], function, true);

    if (!is_1d_json_list(arr_arg))
      throw std::runtime_error(
        "TypeError: numpy.unique() currently supports only 1-D arrays");

    return converter_.get_expr(make_unique_numeric_list(
      arr_arg["elts"].get<std::vector<nlohmann::json>>(),
      "TypeError: numpy.unique() array must contain finite numeric values"));
  }

  if (function == "argsort")
    return handle_argsort_call();

  if (function == "searchsorted")
    return handle_searchsorted_call();

  if (function == "sort")
    return handle_sort_call();

  if (function == "reshape")
  {
    if (call_["args"].size() < 2)
      throw std::runtime_error(
        "TypeError: numpy.reshape() requires array and shape arguments");

    if (std::optional<exprt> view = try_build_reshape_pointer_view())
      return *view;

    const nlohmann::json &original_arr_arg = call_["args"][0];
    if (
      original_arr_arg.is_object() &&
      original_arr_arg.value("_type", "") == "Name" &&
      original_arr_arg.contains("id"))
    {
      const std::string source_id = converter_.resolve_name_symbol_id(
        original_arr_arg["id"].get<std::string>());
      if (!source_id.empty() && converter_.is_tracked_numpy_view_id(source_id))
        throw std::runtime_error(
          "TypeError: numpy.reshape() requires contiguous input");
    }

    nlohmann::json arr_arg = original_arr_arg;
    resolve_numpy_var(arr_arg);

    std::vector<std::size_t> old_shape;
    if (!get_literal_shape(arr_arg, old_shape))
      throw std::runtime_error(
        "TypeError: numpy.reshape() currently supports only constant arrays");

    std::vector<nlohmann::json> flat;
    flatten_json_list(arr_arg, flat);
    std::size_t total = flat.size();

    const std::vector<std::size_t> new_shape = resolve_reshape_shape(total);

    std::size_t offset = 0;
    nlohmann::json result = reshape_flat_to_json(flat, new_shape, 0, offset);
    return converter_.get_expr(result);
  }

  if (std::optional<exprt> ravel_view = handle_ravel_pointer_view_attempt())
    return *ravel_view;
  if (std::optional<exprt> flattened = try_build_view_flatten_copy())
    return *flattened;

  if (function == "ravel" || function == "flatten" || function == "nditer")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy." + function + "() requires an array argument");

    nlohmann::json arr_arg = call_["args"][0];

    if (function == "nditer")
      return get_nditer_list(arr_arg);
    else
    {
      resolve_numpy_var(arr_arg);
      materialize_inline_numpy_constructor_call(arr_arg, converter_.ast());
    }

    std::vector<std::size_t> old_shape;
    if (!get_literal_shape(arr_arg, old_shape))
    {
      nlohmann::json original_arg = call_["args"][0];
      if (original_arg.is_object() && original_arg.value("_type", "") == "Name")
      {
        nlohmann::json decl = json_utils::find_var_decl(
          original_arg["id"],
          converter_.current_function_name(),
          converter_.ast());
        if (decl.contains("value"))
        {
          auto literal_arg = get_literal_numpy_array_arg(decl["value"]);
          if (literal_arg.has_value())
            arr_arg = std::move(*literal_arg);
        }
      }

      if (!get_literal_shape(arr_arg, old_shape))
        throw std::runtime_error(
          "TypeError: numpy." + function +
          "() currently supports only constant arrays");
    }

    std::vector<nlohmann::json> flat;
    flatten_json_list(arr_arg, flat);

    nlohmann::json result;
    result["_type"] = "List";
    result["elts"] = nlohmann::json::array();
    for (const auto &elem : flat)
      result["elts"].push_back(elem);
    return retype_current_lhs_and_return(
      converter_, converter_.get_expr(result));
  }

  if (
    std::optional<exprt> pointer_view_result =
      try_get_pointer_view_call_result())
    return *pointer_view_result;

  if (function == "expand_dims")
  {
    if (call_["args"].size() < 2)
      throw std::runtime_error(
        "TypeError: numpy.expand_dims() requires array and axis arguments");

    nlohmann::json arr_arg = call_["args"][0];
    resolve_numpy_var(arr_arg);

    numeric_value axis_value;
    if (
      !try_extract_numeric_constant(call_["args"][1], axis_value) ||
      !axis_value.is_int)
      throw std::runtime_error(
        "TypeError: numpy.expand_dims() axis must be a concrete integer");

    std::vector<std::size_t> old_shape;
    if (!get_literal_shape(arr_arg, old_shape))
      throw std::runtime_error(
        "TypeError: numpy.expand_dims() currently supports only constant "
        "arrays");

    std::optional<std::size_t> axis =
      normalize_numpy_axis(axis_value.int_value, old_shape.size(), true);
    if (!axis)
      throw std::runtime_error(
        "AxisError: axis " + std::to_string(axis_value.int_value) +
        " is out of bounds for array of dimension " +
        std::to_string(old_shape.size() + 1));

    std::vector<std::size_t> new_shape = old_shape;
    new_shape.insert(new_shape.begin() + *axis, 1);

    std::vector<nlohmann::json> flat;
    flatten_json_list(arr_arg, flat);
    std::size_t offset = 0;
    nlohmann::json result = reshape_flat_to_json(flat, new_shape, 0, offset);
    return converter_.get_expr(result);
  }

  // np.squeeze(a[, axis]) — remove axes of size 1 from the shape.
  if (function == "squeeze")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy.squeeze() requires an array argument");

    nlohmann::json arr_arg = call_["args"][0];
    resolve_numpy_var(arr_arg);

    std::vector<std::size_t> old_shape;
    if (!get_literal_shape(arr_arg, old_shape))
      throw std::runtime_error(
        "TypeError: numpy.squeeze() currently supports only constant arrays");

    std::vector<std::size_t> new_shape;
    if (call_["args"].size() > 1)
    {
      numeric_value axis_value;
      if (
        !try_extract_numeric_constant(call_["args"][1], axis_value) ||
        !axis_value.is_int)
        throw std::runtime_error(
          "TypeError: numpy.squeeze() axis must be a concrete integer");

      std::optional<std::size_t> axis =
        normalize_numpy_axis(axis_value.int_value, old_shape.size(), false);
      if (!axis)
        throw std::runtime_error(
          "AxisError: axis " + std::to_string(axis_value.int_value) +
          " is out of bounds for array of dimension " +
          std::to_string(old_shape.size()));
      if (old_shape[*axis] != 1)
        throw std::runtime_error(
          "ValueError: cannot select an axis to squeeze out which has size not "
          "equal to one");

      for (std::size_t i = 0; i < old_shape.size(); ++i)
        if (i != *axis)
          new_shape.push_back(old_shape[i]);
    }
    else
    {
      for (std::size_t dim : old_shape)
        if (dim != 1)
          new_shape.push_back(dim);
    }

    std::vector<nlohmann::json> flat;
    flatten_json_list(arr_arg, flat);
    std::size_t offset = 0;
    nlohmann::json result = reshape_flat_to_json(flat, new_shape, 0, offset);
    return converter_.get_expr(result);
  }

  if (function == "swapaxes" || function == "moveaxis")
    return handle_axis_permutation_view_call(function);

  if (function == "broadcast_to")
    return handle_broadcast_to_call();

  // np.stack(arrays[, axis]) — join arrays along a new first axis.
  // Only axis=0 is fully supported; other axes are accepted but also lower
  // to axis-0 concatenation (correct for homogeneous 1-D input arrays).
  if (function == "stack")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy.stack() requires a sequence of arrays");

    nlohmann::json seq_arg = call_["args"][0];
    resolve_numpy_var(seq_arg);

    if (
      !seq_arg.is_object() || seq_arg.value("_type", std::string()) != "List" ||
      !seq_arg.contains("elts") || seq_arg["elts"].empty())
      throw std::runtime_error(
        "TypeError: numpy.stack() requires a non-empty list of arrays");

    nlohmann::json result;
    result["_type"] = "List";
    result["elts"] = nlohmann::json::array();
    for (const auto &arr : seq_arg["elts"])
    {
      nlohmann::json elem = arr;
      resolve_numpy_var(elem);
      result["elts"].push_back(elem);
    }
    return converter_.get_expr(result);
  }

  // np.concatenate(arrays[, axis]) — join arrays along an existing axis.
  // Constant-fold path: both operands must be literal lists with matching
  // inner shape.  axis=0 is the default and concatenates along the outermost
  // dimension; other axes are rejected with an explicit error.
  if (function == "concatenate")
  {
    if (call_["args"].empty())
      throw std::runtime_error(
        "TypeError: numpy.concatenate() requires a sequence of arrays");

    // Extract optional axis kwarg (default 0)
    int axis = 0;
    if (call_.contains("keywords"))
    {
      for (const auto &kw : call_["keywords"])
      {
        if (
          kw.value("arg", std::string()) == "axis" &&
          kw["value"].value("_type", std::string()) == "Constant")
          axis = kw["value"]["value"].get<int>();
      }
    }
    if (axis != 0)
      throw std::runtime_error(
        "TypeError: numpy.concatenate() only supports axis=0 currently; "
        "use np.stack() to concatenate along a new axis");

    nlohmann::json seq_arg = call_["args"][0];
    resolve_numpy_var(seq_arg);

    if (
      !seq_arg.is_object() || seq_arg.value("_type", std::string()) != "List" ||
      !seq_arg.contains("elts") || seq_arg["elts"].empty())
      throw std::runtime_error(
        "TypeError: numpy.concatenate() requires a non-empty list of arrays");

    nlohmann::json result;
    result["_type"] = "List";
    result["elts"] = nlohmann::json::array();
    for (const auto &arr : seq_arg["elts"])
    {
      nlohmann::json elem = arr;
      resolve_numpy_var(elem);
      if (
        elem.value("_type", std::string()) != "List" || !elem.contains("elts"))
        throw std::runtime_error(
          "TypeError: numpy.concatenate() currently supports only constant "
          "arrays");
      // Validate inner shapes match: all inputs must have same element shape
      // (checked implicitly — mismatched shapes will produce wrong results;
      // a full shape check would need get_literal_shape on each element).
      for (const auto &e : elem["elts"])
        result["elts"].push_back(e);
    }
    return converter_.get_expr(result);
  }

  // Handle math function calls
  if (is_math_function())
  {
    // np.fmod(x, y) on scalars has the same semantics as math.fmod / C fmod, so
    // delegate to the shared math handler when the operands are not foldable
    // literal lists. For list-backed 1D/2D inputs, fold here with the same
    // broadcasting helper used by the other binary NumPy ops.
    if (function == "fmod" && call_["args"].size() == 2)
    {
      auto lhs = call_["args"][0];
      auto rhs = call_["args"][1];

      std::vector<std::size_t> lhs_shape;
      std::vector<std::size_t> rhs_shape;
      if (
        get_literal_shape(lhs, lhs_shape) && get_literal_shape(rhs, rhs_shape))
      {
        std::vector<std::size_t> result_shape;
        if (
          compute_broadcast_shape(lhs_shape, rhs_shape, result_shape) &&
          result_shape.size() <= 2)
        {
          nlohmann::json folded;
          std::vector<std::size_t> indices;
          if (
            build_broadcast_literal_result(
              function,
              lhs,
              lhs_shape,
              rhs,
              rhs_shape,
              result_shape,
              indices,
              0,
              folded))
          {
            exprt result_expr = converter_.get_expr(folded);
            if (converter_.current_lhs)
            {
              converter_.current_lhs->type() = result_expr.type();
              converter_.update_symbol(*converter_.current_lhs);
            }
            return result_expr;
          }
        }
      }

      exprt lhs_expr = converter_.get_expr(lhs);
      exprt rhs_expr = converter_.get_expr(rhs);
      const typet list_type = type_handler_.get_list_type();
      auto is_container = [&list_type](const exprt &e) {
        return e.type().is_array() || e.type() == list_type ||
               (e.type().is_pointer() && e.type().subtype() == list_type);
      };
      if (is_container(lhs_expr) || is_container(rhs_expr))
        throw std::runtime_error(
          "Unsupported operation: numpy.fmod on array operands");
      return converter_.get_math_handler().handle_fmod(
        lhs_expr, rhs_expr, call_);
    }

    auto is_scalar_node = [](const nlohmann::json &node) {
      const std::string type = node["_type"];
      return type == "Constant" || type == "UnaryOp";
    };

    if (
      call_["args"].size() == 2 && is_scalar_node(call_["args"][0]) &&
      is_scalar_node(call_["args"][1]) &&
      !is_complex_annotated_scalar_node(call_["args"][0]) &&
      !is_complex_annotated_scalar_node(call_["args"][1]))
    {
      return scalar_binary_call(function, allow_numpy_fold);
    }
    broadcast_check(call_["args"]);

    exprt expr = create_expr_from_call();

    auto dtype_size(get_dtype_size());
    if (dtype_size)
    {
      typet t = get_typet_from_dtype();
      if (converter_.current_lhs)
      {
        // Update variable (lhs)
        converter_.current_lhs->type() = t;
        converter_.update_symbol(*converter_.current_lhs);

        // Update rhs expression
        expr.type() = converter_.current_lhs->type();

        // Update all operands' types safely
        for (auto &operand : expr.operands())
          operand.type() = expr.type();

        std::string value_str = expr.value().as_string();
        size_t value_size = count_effective_bits(value_str);

        if (value_size > dtype_size)
        {
          log_warning(
            "{}:{}: Integer overflow detected in {}() call. Consider using a "
            "larger integer type.",
            converter_.current_python_file,
            call_["end_lineno"].get<int>(),
            function_id_.get_function());
          emit_numpy_overflow_assertion(converter_, call_, function_id_);
        }

        if (!expr.value().empty())
        {
          auto length = value_str.length();
          expr.value(value_str.substr(length - dtype_size));
          value_str = expr.value().as_string();
          expr.cformat(std::to_string(std::stoll(value_str, nullptr, 2)));
        }
      }
    }

    return expr;
  }

  throw std::runtime_error("Unsupported NumPy function call: " + function);
}
