#pragma once

#include <python-frontend/numpy/dense_spectrum.h>

#include <python-frontend/numpy/numpy_dtype.h>
#include <python-frontend/numpy/numpy_reducer_shared.h>

#include <python-frontend/function_call/expr.h>
#include <python-frontend/python-list/python_list.h>
#include <nlohmann/json.hpp>
#include <array>
#include <functional>
#include <map>
#include <optional>
#include <utility>
#include <vector>

class symbol_id;
class exprt;
class typet;
class python_converter;

/// The normalized scalar dtype a dtype= argument names, or a specific
/// rejection when it names none.
std::string extract_numpy_dtype_name(
  const nlohmann::json &dtype_node,
  const nlohmann::json &ast);

/// Whether the literal of `np.array(literal)` holds a complex number.
bool numpy_literal_call_is_complex(const nlohmann::json &call);
std::optional<std::size_t>
numpy_literal_string_width(const nlohmann::json &call);

/// The literal `np.array(literal, dtype=...)` stores, cast to its dtype.
nlohmann::json
numpy_literal_with_dtype(const nlohmann::json &call, const nlohmann::json &ast);

enum class norm_order;
struct norm_value;

// Bounds on an eigenvector's residual |A v - lambda v| and on |v.v - 1|.
struct eigen_bounds
{
  double residual;
  double norm;
};

// The same bounds as expressions, which constrain nothing when `excused`.
// The coefficients q[j][c] of vector c over a basis of a space, as
// numpy_call_expr::turn makes them, and whether the last vector is flipped.
struct space_turn
{
  std::vector<std::vector<exprt>> q;
  exprt flip;
};

// The numpy.linalg routes over a matrix known only at run time. Each models
// matrices up to its own order: what one supports implies nothing about
// another, though they share runtime_linalg.
enum class runtime_route
{
  det,
  inverse,
  eigenvalues,
  eigen_pairs,
  singular_values,
  svd_factors
};

struct eigen_relation
{
  exprt residual;
  exprt norm;
  exprt excused;
  // A real matrix's real eigenvalues have real vectors.
  bool real_vectors = true;
};

class numpy_call_expr : public function_call_expr
{
public:
  numpy_call_expr(
    const symbol_id &function_id,
    const nlohmann::json &call,
    python_converter &converter);

  ~numpy_call_expr() override;

  exprt get() override;

  // The construction site's own entry point (function_call_builder::build):
  // applies try_hoist_call_arg_for_view_method ahead of get() the same way
  // get() itself used to, but from outside the class so the check's own
  // decision point is attributed to this small new function instead of
  // inflating get()'s already far-over-threshold decision count (see
  // numpy_call_expr.cpp for the full rationale).
  static exprt build_result(
    const symbol_id &function_id,
    const nlohmann::json &call,
    python_converter &converter);

private:
  // A call nested in an argument restores, rather than clears, the flag.
  const bool outer_build_static_lists_;

  exprt create_expr_from_call();

  // transpose()/flatten()/ravel() and every other descriptor-materialized
  // dispatch (sum/mean/min/max/argsort/searchsorted) over a raw Call
  // argument (e.g. `np.eye(3).transpose()`, rewritten to
  // `np.transpose(np.eye(3))`): hoists it into a temp so the rest of get()
  // sees the already-correct Name case. nullopt (not this shape, or
  // hoisting declined) when get()'s normal dispatch should run unchanged.
  // See numpy_call_expr.cpp for the full rationale, including which methods
  // had to stay excluded (their own Name-argument resolution walks the
  // source AST rather than the descriptor map, so it can't see a temp that
  // exists only in the GOTO IR).
  std::optional<exprt>
  try_hoist_call_arg_for_view_method(const std::string &function);

  // The array a reducer receives, when only a name can carry it (see
  // is_hoistable_array_arg), evaluated once into a named temporary that the
  // reducer reads like any bound array. nullopt for any other argument.
  std::optional<exprt> try_hoist_array_arg();
  bool is_hoistable_array_arg(const nlohmann::json &call) const;
  static exprt reduce_scalar(const std::string &function, const exprt &value);

  // A dispatch whose result shape the static annotator cannot model (e.g.
  // ravel()/flatten(), always 1-D of size = product of the input's dims)
  // reaches an assignment target still carrying the annotator's guess --
  // typically Any/void* -- instead of the concrete type just computed.
  // Retyping the target in place here, the same fixup transpose's own
  // dispatch applies inline (try_transpose_name_arg), is what makes an
  // assignment store the array value directly instead of decaying it to a
  // pointer to match the stale declared type; every subsequent subscript on
  // it would otherwise resolve as a symbolic NONDET rather than the actual
  // element. A separate function (not inlined into get()'s own flatten/
  // ravel branch) so this decision point is attributed here instead of
  // adding to get()'s already far-over-threshold count.
  static exprt
  retype_current_lhs_and_return(python_converter &converter, exprt value);

  // np.arange(...) with constant, small arguments materialized to a literal
  // list, falling back to the operational model for genuinely non-constant
  // arguments (see numpy_call_expr.cpp for the full rationale). Split out of
  // get() to keep that function's own decision count from growing further.
  exprt get_arange_expr();

public:
  /// The literal list the `np.arange` @p call builds, in its dtype, a Name
  /// among its arguments read from its declaration for code in @p function;
  /// nullopt when the arguments are not constants.
  static std::optional<nlohmann::json> arange_literal(
    const nlohmann::json &call,
    const std::string &function,
    const nlohmann::json &ast);

private:
  bool binds_static_array(const nlohmann::json &list) const;
  long long eye_diagonal_offset(const std::string &function) const;
  static std::size_t eye_dimension(const nlohmann::json &node);
  nlohmann::json eye_literal(
    const std::string &function,
    std::size_t rows,
    std::size_t cols) const;
  exprt full_size_temporary(exprt size_expr);
  exprt literal_constructor_expr(const nlohmann::json &list);
  // The element type of the array built from the literal @p list: a fixed-width
  // string, or empty for the literal's own.
  typet constructor_element_type(const nlohmann::json &list) const;
  void reject_unmodelled_operands(const std::string &function) const;
  void reject_array_copy_with_dtype(const std::string &function) const;
  void reject_narrow_float_mean(
    const std::string &function,
    const nlohmann::json &arg) const;
  bool is_string_operand(const nlohmann::json &arg) const;
  bool is_complex_operand(const nlohmann::json &arg) const;
  // @p build run with constructor_element_type(@p list) at the leaves of
  // the static arrays it builds.
  exprt with_element_type(
    const nlohmann::json &list,
    const std::function<exprt(const nlohmann::json &)> &build);
  exprt typed_static_array(const nlohmann::json &list, const typet &shape);
  exprt full_of_runtime_fill(const std::vector<std::size_t> &dims);
  // The points of this linspace() call as a literal list.
  nlohmann::json linspace_literal(
    const nlohmann::json &start_node,
    const nlohmann::json &stop_node,
    const nlohmann::json &num_node) const;

  bool is_math_function() const;

  void broadcast_check(const nlohmann::json &operands) const;

  std::string get_dtype() const;
  typet get_typet_from_dtype() const;
  std::optional<numpy_dtypet> runtime_fill_dtype() const;
  typet string_element_type(std::size_t literal_width) const;
  std::optional<exprt> full_of_array_fill(
    const std::vector<std::size_t> &dims,
    const nlohmann::json &fill_node);
  std::optional<std::vector<nlohmann::json>>
  narrow_float_mean_nodes(const nlohmann::json &operand) const;
  std::optional<exprt> try_narrow_float_reduce(const std::string &function);
  exprt full_of_literal_array(
    const std::vector<std::size_t> &dims,
    const nlohmann::json &fill);
  std::optional<exprt> try_narrow_operand_call(const std::string &function);
  std::optional<std::vector<nlohmann::json>>
  complex_element_nodes(const nlohmann::json &operand) const;
  std::optional<nlohmann::json>
  complex_reducer_operand(const std::string &function) const;
  std::optional<exprt> try_complex_reducer(const std::string &function);
  exprt complex_truth_reduce(
    const std::string &function,
    const std::vector<nlohmann::json> &nodes);
  exprt complex_value_reduce(
    const std::string &function,
    const std::vector<nlohmann::json> &nodes);
  bool is_narrow_operand(const nlohmann::json &arg) const;
  bool has_narrow_operand() const;
  std::optional<exprt> narrow_ufunc_as_operator(const std::string &function);
  std::optional<exprt>
  call_with_narrow_constructors_bound(const std::string &function);
  size_t get_dtype_size() const;

  // `*_like`'s element type from dtype= (an override) or the base array's
  // own type. Split out of get() to keep that function's own decision count
  // from growing further.
  typet resolve_like_element_type(const typet &base_type);

  // full()/eye()/identity()/linspace()'s literal list, cast to a dtype=
  // keyword the same way np.array()'s own dispatch already does
  // (cast_numpy_literal_to_dtype); a no-op when dtype= is absent. Split out
  // of get() to keep that function's own decision count from growing
  // further.
  nlohmann::json apply_constructor_dtype(nlohmann::json node);

  // Looks up a keyword argument by name in the call's "keywords" array (e.g.
  // offset=/axis1=/dtype=), or nullptr if absent. Shared by every 2-D-only
  // view/reduction dispatch (diagonal/trace/fill_diagonal) that rejects
  // out-of-scope keyword arguments.
  const nlohmann::json *find_keyword_arg(const std::string &name) const;

  void reject_invalid_eye_identity_args(const std::string &function) const;

  nlohmann::json eye_column_arg_or_default(
    const std::string &function,
    const nlohmann::json &default_arg) const;

  // Routes to the below for "diagonal"/"trace"/"fill_diagonal"/"ravel",
  // std::nullopt otherwise. Split out of get() for the same reason as
  // get_arange_expr(): keeping that function's own decision count from
  // growing further as ADR-NP-003 etapa 2 lands more pointer-view call
  // forms.
  std::optional<exprt> try_get_pointer_view_call_result();

  // Literal offset= for diagonal/trace, shared since both accept it as
  // either the 2nd positional argument or the offset= keyword and reject
  // anything non-constant the same way. error_context names the caller
  // ("diagonal"/"trace") in the thrown TypeError.
  long long extract_literal_diagonal_offset(const char *error_context);

  exprt handle_diagonal_call();
  exprt handle_trace_call();
  exprt handle_fill_diagonal_call();
  std::optional<exprt> handle_ravel_pointer_view_attempt();
  exprt handle_axis_permutation_view_call(const std::string &function);

  exprt return_retyped_or_temp(exprt value);

  exprt build_default_axis_transpose_expr(
    const exprt &source_expr,
    const std::string &error_message);

  // numpy.transpose()'s parameter-shaped fast path: when `t` (the single-
  // pointer-unwrapped type of `arg`) isn't a fully nested 2-D array -- most
  // commonly a 2-D parameter, whose C-ABI row-pointer decay
  // (register_function_argument) loses the outer dimension -- rebuilds a
  // genuine nested array from the parameter's tracked full shape
  // (numpy_param_shapes_) and returns the transposed value directly.
  // nullopt for anything the descriptor materialization declines (rank 1,
  // non-2-D, or not a tracked array at all), leaving the caller's own
  // fully-nested-array handling (e.g. a local array) unchanged. Split out of
  // create_expr_from_call to keep that function's own decision count down.
  std::optional<exprt>
  try_transpose_decayed_2d_param(const nlohmann::json &arg, typet t);

  // The full body of create_expr_from_call's `function == "transpose"`
  // dispatch over a resolved Name argument: the parameter-shaped fast path
  // above, the fully-nested 2-D case (materializing via a C-call or a
  // direct value depending on whether current_lhs exists yet), and the
  // already-1-D passthrough. nullopt when none apply, so the caller falls
  // through to the shared list_arg handling below unchanged. Split out of
  // create_expr_from_call to keep that function's own decision count down.
  std::optional<exprt>
  try_transpose_name_arg(const nlohmann::json &arg, const exprt &arg_expr);

  // np.argsort()/np.searchsorted()/np.sort()'s full dispatch bodies (axis/
  // keyword parsing, the axis-aware/view-aware descriptor path, and the
  // literal-only fallback). Each always returns or throws, never falls
  // through, so get() calling it is a one-for-one replacement of its own
  // former `if (function == "...")` body -- moving that body's decision
  // count out of get() to keep that function's own count from growing.
  exprt handle_argsort_call();
  exprt handle_searchsorted_call();
  exprt handle_sort_call();

  // numpy.argsort()'s axis argument: positional (2nd arg) or axis= keyword,
  // never both. Split out of handle_argsort_call to keep that function's
  // own decision count down.
  const nlohmann::json *resolve_argsort_axis_node() const;

  // numpy.sort()'s axis argument: positional (2nd arg) or axis= keyword,
  // never both; None flattens, otherwise a literal integer, or throws.
  // Split out of handle_sort_call to keep that function's own decision
  // count down.
  void parse_sort_axis_and_keywords(bool &flatten, long long &axis);
  exprt handle_broadcast_to_call();
  std::optional<exprt>
  try_build_nditer_descriptor_list(const nlohmann::json &arg);
  std::vector<std::size_t>
  resolve_reshape_shape(std::optional<std::size_t> total) const;
  std::optional<exprt> try_build_reshape_pointer_view();
  std::optional<exprt> reshape_strided_view(
    python_list &list,
    const python_list::strided_view_desc &strided,
    const nlohmann::json &arg,
    bool as_view) const;
  static bool
  axes_are_symbolic(const std::vector<python_list::strided_axis> &axes);
  bool describe_view_operand(
    const nlohmann::json &arg,
    python_list &list,
    std::optional<python_list::strided_view_desc> &source);
  exprt emit_strided_result(
    python_list &list,
    const python_list::strided_view_desc &source,
    const std::vector<python_list::strided_axis> &axes,
    bool readonly);
  std::optional<exprt> try_build_view_flatten_copy();
  std::optional<exprt> try_build_axis_permutation_view();
  std::optional<exprt> try_build_shape_only_view();
  std::optional<exprt> try_materialize_descriptor_copy_call();
  std::optional<exprt>
  try_materialize_descriptor_array_call(nlohmann::json &array_arg);
  std::optional<exprt> try_reduce_descriptor_call(const std::string &function);
  std::optional<exprt> try_reduce_descriptor_call_along_axis(
    const std::string &function,
    const std::pair<std::vector<std::size_t>, std::vector<exprt>>
      &materialized);
  void reject_unsupported_nditer_keywords(const nlohmann::json &arg) const;
  bool is_runtime_layout_view(const nlohmann::json &arg) const;
  exprt get_nditer_list(const nlohmann::json &arg);
  exprt scalar_binary_call(const std::string &function, bool allow_numpy_fold);
  exprt lapack_value(double exact, double radius);
  exprt numpy_math_value(const std::string &function, double x);
  std::optional<exprt> try_numpy_math_constant();
  std::optional<exprt> try_bounded_ufunc(const std::string &function);
  exprt bounded_binary_ufunc(const std::string &function);
  std::optional<exprt> try_runtime_power(const std::string &function);
  bool may_hold_float(const nlohmann::json &arg);
  std::optional<exprt> try_arithmetic_ufunc(const std::string &function);
  exprt integer_power(const exprt &base, const exprt &exponent);
  std::optional<exprt> try_refused_operand_kind(const std::string &function);
  std::optional<exprt>
  unary_element(const std::string &function, const exprt &x);
  exprt reciprocal_element(const exprt &x);
  std::optional<exprt> power_element(
    const std::string &function,
    const typet &leaf,
    const exprt &a,
    const exprt &b);
  std::optional<exprt> division_element(
    const std::string &function,
    const typet &leaf,
    const exprt &a,
    const exprt &b);
  exprt arithmetic_element(
    const std::string &function,
    const typet &leaf,
    const std::vector<exprt> &x);
  exprt broadcast_elements(
    const std::vector<exprt> &operands,
    const std::vector<std::size_t> &shape,
    const typet &leaf,
    std::size_t depth,
    const std::function<exprt(const std::vector<exprt> &)> &f);
  std::vector<std::size_t> ufunc_shape(
    const std::vector<exprt> &operands,
    std::optional<std::size_t> out_index);
  /// An exception NumPy raises for a selected element `when` holds.
  struct ufunc_check
  {
    std::string type, message;
    std::function<exprt(const std::vector<exprt> &)> when;
  };
  exprt apply_ufunc(
    const std::string &function,
    const std::vector<exprt> &inputs,
    const typet &leaf,
    const std::function<exprt(const std::vector<exprt> &)> &f,
    const ufunc_check *check = nullptr);
  std::optional<exprt> ufunc_mask(const std::string &function);
  exprt mask_operand(const std::string &function, const nlohmann::json &node);
  exprt boolean_mask(const std::string &function, const nlohmann::json &node);
  exprt elementwise_relation(const irep_idt &id, std::vector<exprt> operands);
  static exprt truth_of(const exprt &element);
  /// The array out= writes (a view's pointer, or the array) and its elements
  /// as read before the call.
  struct ufunc_output
  {
    exprt target;
    exprt value;
  };
  std::optional<ufunc_output>
  ufunc_out(const std::string &function, std::size_t arity, const typet &leaf);
  struct ufunc_plan
  {
    std::optional<ufunc_output> out;
    std::optional<exprt> mask;
    std::vector<exprt> operands;
    std::vector<std::size_t> shape;
  };
  exprt ufunc_error_value(const std::vector<exprt> &inputs, const typet &leaf);
  exprt selected_fault(
    const ufunc_check &check,
    const std::optional<exprt> &mask,
    const std::vector<exprt> &e,
    const std::vector<exprt> &elements);
  ufunc_plan plan_ufunc(
    const std::string &function,
    const std::vector<exprt> &inputs,
    const typet &leaf);
  exprt out_operand(const std::string &function, const nlohmann::json &node);
  void reject_unwritable_out(const exprt &target);
  exprt write_out(const exprt &target, const exprt &result);
  std::optional<exprt> try_runtime_math(const std::string &function);
  std::optional<exprt>
  elementwise_math(const std::string &function, const nlohmann::json &arg);
  const std::string &canonical_function();
  exprt
  elementwise_operand(const std::string &function, const nlohmann::json &arg);
  std::optional<exprt>
  copy_of_view(const std::string &function, const exprt &operand);
  void
  reject_non_numeric_elements(const std::string &function, const typet &type);
  exprt bind_array_once(const exprt &array);
  exprt bind_once(const exprt &value);
  exprt retype_lhs(const exprt &result);
  std::optional<exprt> try_float_predicate(const std::string &function);
  exprt numpy_math_list(const std::string &function, const nlohmann::json &arg);
  std::optional<exprt> literal_array_operand(const nlohmann::json &arg);
  exprt linalg_unary(
    const std::string &function,
    const std::function<void(nlohmann::json &)> &resolve);
  exprt constant_linalg(
    const std::string &function,
    const std::vector<std::vector<double>> &m);
  exprt runtime_linalg(
    const std::string &function,
    const std::vector<std::vector<exprt>> &m,
    const std::vector<exprt> &b = {});
  runtime_route runtime_route_of(const std::string &function) const;
  exprt runtime_decomposition(
    runtime_route route,
    const std::string &function,
    const std::vector<std::vector<exprt>> &m);
  exprt runtime_solve(
    const nlohmann::json &original_a,
    const nlohmann::json &original_b);
  exprt runtime_inverse(
    const std::vector<std::vector<exprt>> &m,
    const std::vector<exprt> &b);
  exprt linalg_solve_call(
    const nlohmann::json &original_a,
    const nlohmann::json &original_b,
    nlohmann::json a,
    nlohmann::json b);
  exprt nondet_bool();
  exprt nondet_value(const typet &type, const std::string &name);
  exprt eigenvalues(const std::vector<std::vector<double>> &m);
  exprt eigen_decomposition(const std::vector<std::vector<double>> &m);
  std::vector<exprt> in_any_order(const std::vector<exprt> &values);
  std::vector<exprt>
  symmetric_eigenvalues(const std::vector<std::vector<double>> &m);
  std::vector<exprt> permutation_slots(std::size_t n);
  std::vector<exprt> with_any_sign(const std::vector<exprt> &v);
  exprt selected_box(
    const exprt &slot,
    const std::vector<double> &exacts,
    double radius);
  exprt selected_box(
    const exprt &slot,
    const std::vector<double> &exacts,
    const std::vector<double> &radii);
  std::vector<exprt>
  dense_eigenvalues(const std::vector<std::vector<double>> &m);
  std::vector<exprt> squared_eigenvalues(
    const dense_spectrum::eigenvalue_squares &squares,
    const std::vector<exprt> &slots);
  exprt squared_eigen_pairs(const std::vector<std::vector<double>> &m);
  std::vector<exprt> squared_column(
    const dense_spectrum::eigenvalue_squares &squares,
    const std::map<std::size_t, dense_spectrum::eigenvector_space> &spaces,
    const exprt &slot,
    const exprt &lambda,
    const std::vector<exprt> &previous);
  void assume_conjugate_pairs(
    const std::vector<exprt> &re,
    const std::vector<exprt> &im);
  void dense_eigen_pairs(
    const std::vector<std::vector<double>> &m,
    std::vector<exprt> &values,
    std::vector<std::vector<exprt>> &columns,
    eigen_bounds &bounds);
  void eigen_pair_2x2(
    const std::vector<std::vector<double>> &m,
    std::vector<exprt> &values,
    std::vector<std::vector<exprt>> &columns,
    eigen_bounds &bounds);
  std::vector<exprt>
  signed_column(const std::vector<double> &exact, double radius);
  exprt linalg_tuple(const std::vector<exprt> &parts);
  std::vector<exprt> eigenvalue_pair(const std::vector<std::vector<double>> &m);
  exprt singular_values(const std::vector<std::vector<double>> &m);
  bool svd_values_only() const;
  bool svd_flag(const std::string &name, bool fallback) const;
  void bind_svd_relations(
    const std::vector<std::vector<double>> &m,
    const dense_spectrum::singular_system &system,
    const std::array<exprt, 3> &factors,
    const std::pair<double, double> &radii,
    const std::array<std::vector<bool>, 2> &boxed);
  void relate_near(const exprt &sum, double target, double bound);
  void relate_orthogonality(
    const exprt &factor,
    bool columns,
    const dense_spectrum::matrix &vectors,
    const std::vector<bool> &boxed,
    double radius);
  void relate_singular_vectors(
    const std::vector<std::vector<double>> &m,
    const std::array<exprt, 3> &factors,
    const std::vector<std::size_t> &columns);
  void relate_free_vectors(
    const std::vector<std::vector<double>> &m,
    const exprt &factor,
    bool columns,
    std::size_t count,
    std::size_t rank);
  std::vector<std::vector<exprt>> vectors_past_rank(
    const dense_spectrum::matrix &vectors,
    const dense_spectrum::matrix &rest,
    std::size_t rank,
    double radius);
  space_turn turn(std::size_t dimension, std::size_t count);
  std::vector<std::vector<exprt>> space_vectors(
    const dense_spectrum::matrix &basis,
    std::size_t count,
    double tilt,
    const space_turn &turn);
  void determined_vectors(
    const dense_spectrum::singular_system &system,
    const std::vector<bool> &pairs,
    double radius,
    std::vector<std::vector<exprt>> &us,
    std::vector<std::vector<exprt>> &vs,
    std::array<std::vector<bool>, 2> &boxed,
    std::vector<std::size_t> &free_columns);
  exprt linalg_decomposition(
    const std::string &function,
    const std::vector<std::vector<double>> &m);
  void assume_singular_order(const std::vector<exprt> &sigmas);
  exprt linalg_inverse(const std::vector<std::vector<double>> &m);
  exprt bounded_inverse(const std::vector<std::vector<double>> &m);
  void raise_singular_matrix();
  void raise_linalg(
    const std::string &type,
    const std::string &message,
    const exprt &when);
  exprt raise_linalg_fault(const std::string &type, const std::string &message);
  exprt bounded_solve(
    const std::string &function,
    const std::vector<std::vector<double>> &m,
    const std::vector<double> &b);
  void unwrap_linalg_operand(nlohmann::json &arg) const;
  std::vector<std::vector<exprt>> runtime_entries(
    const nlohmann::json &arg,
    std::optional<std::vector<int>> &shape);
  exprt within_radius(const exprt &value, const exprt &radius);
  void
  assume_near(const exprt &residual, const exprt &bound, const exprt &excused);
  std::vector<std::pair<exprt, exprt>>
  runtime_eigenvalues(const std::vector<std::vector<exprt>> &m);
  std::vector<std::pair<exprt, exprt>>
  runtime_eigenvalues_3x3(const std::vector<std::vector<exprt>> &m);
  std::vector<std::pair<exprt, exprt>>
  runtime_spectrum(const std::vector<std::vector<exprt>> &m);
  exprt runtime_eigen_pairs(const std::vector<std::vector<exprt>> &m);
  void bind_backward_residual(
    const std::vector<std::vector<exprt>> &m,
    const std::vector<exprt> &x,
    const std::vector<exprt> &b,
    const std::pair<exprt, exprt> &norms);
  exprt clustered_eigen_pairs(const std::vector<std::vector<double>> &m);
  std::vector<exprt> separated_column(
    const std::vector<std::vector<double>> &m,
    const dense_spectrum::symmetric_system &system,
    const exprt &re,
    const exprt &im);
  exprt runtime_singular_values(const std::vector<std::vector<exprt>> &m);
  exprt runtime_singular_values_of(const std::vector<std::vector<exprt>> &m);
  exprt runtime_hermitian_values(const std::vector<std::vector<exprt>> &m);
  exprt runtime_svd_factors(const std::vector<std::vector<exprt>> &m);
  exprt dense_svd_factors(const std::vector<std::vector<double>> &m);
  void bind_complex_eigenvector(
    const std::vector<std::vector<exprt>> &m,
    const exprt &lambda,
    const std::vector<exprt> &v,
    const eigen_relation &relation);
  exprt complex_spectrum(
    const std::vector<std::vector<double>> &m,
    bool with_vectors);
  exprt complex_input_spectrum(
    const dense_spectrum::complex_matrix &m,
    bool with_vectors);
  exprt spectrum_result(
    const dense_spectrum::complex_matrix &m,
    const dense_spectrum::complex_eigen_system &system,
    bool with_vectors,
    bool real_input);
  std::vector<exprt> spectrum_order(
    const std::vector<std::vector<std::size_t>> &orders,
    const std::vector<bool> &is_second,
    std::vector<exprt> &second);
  std::vector<std::vector<exprt>> eigenvector_columns(
    const dense_spectrum::complex_matrix &m,
    const dense_spectrum::complex_eigen_system &system,
    const std::vector<exprt> &slots,
    const std::vector<exprt> &second,
    eigen_bounds &bounds);
  exprt bound_eigen_tuple(
    const std::vector<std::vector<exprt>> &m,
    const std::vector<exprt> &values,
    const std::vector<std::vector<exprt>> &columns,
    const std::optional<eigen_relation> &relation);
  exprt stored(const exprt &value);
  exprt symbolic_det(const std::vector<std::vector<exprt>> &m);
  exprt symbolic_norm(const nlohmann::json &arg, norm_order order);
  exprt runtime_spectral_norm(
    const std::vector<std::vector<exprt>> &m,
    norm_order order);
  exprt spectral_norm(const exprt &s, std::size_t k, norm_order order);
  exprt constant_matrix_norm(
    const std::vector<std::vector<double>> &m,
    norm_order order);
  exprt linalg_norm(const std::function<void(nlohmann::json &)> &unwrap);
  exprt linalg_norm_axes(
    const std::vector<std::vector<double>> &matrix,
    std::size_t rank,
    const std::pair<long long, long long> &axes,
    norm_order order,
    bool keepdims);
  exprt linalg_norm_axis(
    const std::vector<std::vector<double>> &matrix,
    long long axis,
    norm_order order,
    double power,
    bool keepdims);
  exprt norm_array(const std::vector<std::vector<exprt>> &rows, bool as_matrix);
  exprt bounded_norm(const norm_value &norm);
  exprt linalg_solve(
    const std::string &function,
    const std::vector<std::vector<double>> &m,
    const std::vector<double> &b);
  exprt linalg_solve_matrix(
    const std::vector<std::vector<double>> &m,
    const std::vector<std::vector<double>> &b);
  exprt column_matrix(const std::vector<exprt> &columns, std::size_t rows);
  exprt svd_factors(const std::vector<std::vector<double>> &m);
  std::vector<exprt> vh_row(
    std::vector<exprt> row,
    const exprt &sigma,
    double computed,
    double radius);
  exprt lapack_vector(const std::vector<double> &exact, double radius);
  exprt
  lapack_matrix(const std::vector<std::vector<double>> &exact, double radius);
  void report_integer_overflow(bool underflow, bool check);
  exprt integer_in_dtype(const BigInt &exact, const typet &t);
  typet scalar_dtype_result();
  std::optional<exprt> fold_scalar_binary(
    const std::string &function,
    const numeric_value &lhs,
    const numeric_value &rhs,
    const typet &t);
  exprt unfolded_scalar_binary(
    const std::string &function,
    const numeric_value &lhs,
    const numeric_value &rhs,
    const typet &t);
  void reject_unsupported_transpose_axes_rank(const std::string &function);

  // sum/prod/min/max/mean/argmin/argmax's flattened fallback path (a
  // genuine inline literal, or argmin/argmax, which never go through
  // try_reduce_descriptor_call's own keyword check). Split out of get() for
  // the same reason as get_arange_expr()/try_get_pointer_view_call_result().
  void reject_unsupported_flattened_reducer_keywords(
    const std::string &function) const;

  // argmin/argmax's own axis= handling: they have no descriptor-call fast
  // path (try_reduce_descriptor_call only covers sum/mean/min/max), so this
  // is checked directly against the already-resolved array node, ahead of
  // reject_unsupported_flattened_reducer_keywords's generic "no keywords at
  // all" rejection. Returns nullopt (no axis given) to fall through to that
  // existing flattened path unchanged.
  std::optional<exprt> try_argmin_argmax_along_axis(
    const std::string &function,
    const nlohmann::json &arg);

  // One-line dispatch guard so adding argmin/argmax's axis fast path does not
  // grow get()'s own decision count -- same reasoning as get_arange_expr()/
  // try_get_pointer_view_call_result().
  std::optional<exprt> try_argmin_argmax_axis_result(
    const std::string &function,
    const nlohmann::json &arg);

  // sum/prod have a defined identity result over zero elements; every other
  // flattened reducer must reject instead. Split out of get() to keep that
  // function's own decision count from growing further.
  exprt empty_reducer_identity_result(const std::string &function) const;

  // np.any(a, ...)/np.all(a, ...) are dispatched here (is_numpy_call()
  // routes any np.<attr>(...) call through numpy_call_expr::get() before
  // function_call_expr's own table-driven dispatch -- the one that would
  // otherwise reach handle_any()/handle_all() -- ever runs). One-line
  // dispatch guard for the same reason as get_arange_expr()/
  // try_get_pointer_view_call_result().
  std::optional<exprt> try_any_all_result(const std::string &function);
  std::optional<exprt> try_early_result(const std::string &function);

  // Resolves median/percentile/argsort/searchsorted's array argument to a
  // literal List node: a List stays as-is; a Name is followed to its own
  // declaration's value only when inline_only is false AND the name has a
  // single assignment in scope (find_var_decl() otherwise returns the first
  // textual assignment, not the one reaching this call -- see
  // argsort_reassigned_array_fail). Throws when the (possibly resolved)
  // argument still isn't a literal List. A member function rather than a
  // lambda local to get() so its own decision count is attributed here
  // instead of inflating get()'s.
  nlohmann::json resolve_literal_numpy_array_input(
    nlohmann::json arr_arg,
    const std::string &function_name,
    bool inline_only = false);

  // Resolves `raw_arg` -- a Name already bound to a concrete numpy array, or
  // a call to a user function returning one (direct, or via a local
  // variable) -- through the same descriptor-materialization path
  // sort()/argsort() already use for a Name, instead of searchsorted's own
  // AST-literal-tracing-only resolution. See numpy_call_expr.cpp for the
  // full rationale.
  std::optional<std::vector<exprt>>
  resolve_searchsorted_array_via_descriptor(const nlohmann::json &raw_arg);

  // sorter=argsort(<the same array>) over a descriptor-resolved array: an
  // exprt-level stable-sort gather (bubble_sort_numpy_paired) over
  // resolve_searchsorted_array_via_descriptor's elements, since they are
  // index expressions into a local array and almost never compile-time
  // constant the way a genuine AST literal's elements would be. nullopt for
  // anything else (a different array's argsort, a literal index array, an
  // array the descriptor path itself can't resolve). See numpy_call_expr.cpp
  // for the full rationale.
  std::optional<std::vector<exprt>>
  resolve_searchsorted_sorted_values_via_descriptor(
    const nlohmann::json &raw_arg,
    const nlohmann::json &sorter_node,
    const std::string &array_name);

  // Evaluates `call_node` (a call to a user function) exactly once by
  // synthesizing `<temp> = call_node` and converting it through the normal
  // assignment pipeline, so side effects execute once and the temp's numpy
  // array metadata is registered like any other local-array-return
  // assignment. Returns a Name node referencing the temp; nullopt when
  // there is no current block to emit into.
  std::optional<nlohmann::json>
  hoist_call_argument_into_temp(const nlohmann::json &call_node);

  // handle_searchsorted_call's dispatch once its array argument resolved via
  // resolve_searchsorted_array_via_descriptor (no sorter= given -- see that
  // function). Split out to keep handle_searchsorted_call's own decision
  // count down.
  exprt handle_searchsorted_call_over_descriptor(
    std::vector<exprt> values,
    bool right);

  // A same-shaped placeholder for handle_searchsorted_call's array argument
  // when it is a user function call reached during a discarded type-probe
  // pass (hoisting would evaluate it an extra time); nullopt otherwise. See
  // numpy_call_expr.cpp for the full rationale.
  std::optional<exprt> try_searchsorted_probe_placeholder();

  // The AST-literal resolution only, declining (nullopt) rather than
  // throwing. See numpy_call_expr.cpp for the full rationale.
  std::optional<nlohmann::json>
  try_resolve_searchsorted_literal_array(const std::string &function);

  // resolve_searchsorted_array_via_descriptor plus the dispatch to
  // handle_searchsorted_call_over_descriptor, as a single nullopt-on-decline
  // step.
  std::optional<exprt> try_searchsorted_call_over_descriptor(bool right);

  // Validates `arr_arg`'s shape and applies `sorter_node`/sortedness,
  // returning the space handle_searchsorted_call_over_literal searches. See
  // numpy_call_expr.cpp for the full rationale.
  nlohmann::json resolve_searchsorted_space(
    nlohmann::json arr_arg,
    const nlohmann::json *sorter_node,
    const std::string &array_name);

  // handle_searchsorted_call's final step over an AST-literal `search_space`.
  exprt handle_searchsorted_call_over_literal(
    nlohmann::json search_space,
    bool right);

  std::optional<exprt> try_searchsorted_sorter_descriptor_fallback(
    const nlohmann::json *sorter_node,
    const std::string &array_name,
    bool right);

  exprt finish_searchsorted_call(
    std::optional<nlohmann::json> literal_arg,
    const nlohmann::json *sorter_node,
    const std::string &array_name,
    bool right);

  // np.sum(identity(x))/np.argmin(identity(x)): a reducer's argument reaches
  // get() as a raw Call node when it is itself a nested call, never through
  // function_call_expr's own dispatch (where try_fold_identity_array_return
  // handles the equivalent `y = identity(x)` case). Reuses the same
  // converter-level substitution for a pure, argument-only return (e.g.
  // `def identity(a): return a`), inlining it to that substituted
  // expression -- typically a bare Name the caller's own resolve_var can
  // then resolve as usual -- so it is left unchanged for anything else
  // (multi-statement bodies, non-argument locals, keyword calls).
  nlohmann::json try_inline_pure_call_arg(nlohmann::json arg) const;
};
