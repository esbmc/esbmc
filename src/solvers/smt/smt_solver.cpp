#include "irep2/irep2_expr.h"
#include <cfloat>
#include <iomanip>
#include <solvers/prop/literal.h>
#include <solvers/smt/smt_solver.h>
#include <solvers/smt/array_conv.h>
#include <solvers/smt/fp/ir_ieee_conv.h>
#include <solvers/smt/smt_fp_rounding_utils.h>
#include <sstream>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/expr/type_byte_size.h>
#include <cmath>
#include <limits>

// Helpers extracted from z3_convt.

static std::string extract_magnitude(const std::string &v, unsigned width)
{
  return integer2string(binary2integer(v.substr(0, width / 2), true), 10);
}

static std::string extract_fraction(const std::string &v, unsigned width)
{
  return integer2string(binary2integer(v.substr(width / 2, width), false), 10);
}

static std::string double2string(double d)
{
  std::ostringstream format_message;
  format_message << std::setprecision(12) << d;
  return format_message.str();
}

static std::string itos(int64_t i)
{
  std::stringstream ss;
  ss << i;
  return ss.str();
}

const smt_solver_baset::member_positionst &
smt_solver_baset::positions_of_members(const type2tc &t) const
{
  if (
    auto it = member_positions_by_node.find(t.get());
    it != member_positions_by_node.end())
    return *it->second.second;

  auto [entry, inserted] = member_positions.try_emplace(t);
  if (inserted)
  {
    unsigned int idx = 0;
    // A repeated name keeps its first position.
    for (const irep_idt &name : struct_union_member_names(t))
      entry->second.emplace(name, idx++);
  }
  member_positions_by_node.emplace(t.get(), std::pair{t, &entry->second});
  return entry->second;
}

unsigned int smt_solver_baset::get_member_name_field(
  const type2tc &t,
  const irep_idt &name) const
{
  // Pointer types lower to the synthetic pointer_struct tuple in SMT;
  // for them the named lookup uses pointer_struct's member_names.
  const type2tc &lookup_type = is_pointer_type(t) ? pointer_struct : t;
  const member_positionst &positions = positions_of_members(lookup_type);
  if (auto it = positions.find(name); it != positions.end())
    return it->second;

  // Never fall out returning names.size(): both callers index a tuple with the
  // result, project() reading and update() writing, so an out-of-range answer
  // is an out-of-bounds access rather than a diagnosable error. The assert
  // that used to stand here vanished under NDEBUG.
  log_error(
    "Member '{}' is not a field of {}, whose members are: {}",
    name,
    struct_union_name(lookup_type),
    fmt::join(struct_union_member_names(lookup_type), ", "));
  throw std::string("member name not found in struct type");
}

unsigned int smt_solver_baset::get_member_name_field(
  const type2tc &t,
  const expr2tc &name) const
{
  const constant_string2t &str = to_constant_string2t(name);
  return get_member_name_field(t, str.value);
}

smt_solver_baset::smt_solver_baset(
  const namespacet &_ns,
  const optionst &_options)
  : ctx_level(0), boolean_sort(nullptr), ns(_ns), options(_options)
{
  int_encoding = options.get_bool_option("int-encoding");
  ir_ieee = options.get_bool_option("ir-ieee");
  tuple_api = nullptr;
  array_api = nullptr;
  fp_api = nullptr;
  ra_api = nullptr;
  ir_ieee_api = std::make_unique<ir_ieee_convt>(this);

  std::vector<type2tc> members;
  std::vector<irep_idt> names;

  /* TODO: pointer_object is actually identified by an 'unsigned int' number */
  members.push_back(ptraddr_type2()); /* CHERI-TODO */
  members.push_back(ptraddr_type2());
  names.emplace_back("pointer_object");
  names.emplace_back("pointer_offset");
  if (config.ansi_c.cheri)
  {
    members.push_back(ptraddr_type2());
    names.emplace_back("pointer_cap_info");
  }

  pointer_struct = struct_type2tc(members, names, names, "pointer_struct");

  pointer_logic.emplace_back();

  addr_space_sym_num.push_back(0);

  renumber_map.emplace_back();

  members.clear();
  names.clear();
  members.push_back(ptraddr_type2()); /* CHERI-TODO */
  members.push_back(ptraddr_type2()); /* CHERI-TODO */
  names.emplace_back("start");
  names.emplace_back("end");
  addr_space_type = struct_type2tc(members, names, names, "addr_space_type");

  /* indexed by pointer_object2t expressions */
  addr_space_arr_type = array_type2tc(addr_space_type, expr2tc(), true);

  addr_space_data.emplace_back();

  machine_ptr = get_uint_type(config.ansi_c.pointer_width()); /* CHERI-TODO */

  ptr_foo_inited = false;
}

smt_solver_baset::~smt_solver_baset() = default;

void smt_solver_baset::set_tuple_iface(tuple_iface *iface)
{
  assert(tuple_api == nullptr && "set_tuple_iface should only be called once");
  tuple_api = iface;
}

void smt_solver_baset::set_array_iface(array_iface *iface)
{
  assert(array_api == nullptr && "set_array_iface should only be called once");
  array_api = iface;
}

void smt_solver_baset::set_fp_conv(fp_convt *iface)
{
  assert(fp_api == nullptr && "set_fp_iface should only be called once");
  fp_api = iface;
}

void smt_solver_baset::set_tuple_iface(std::unique_ptr<tuple_iface> iface)
{
  set_tuple_iface(iface.get());
  owned_tuple_api = std::move(iface);
}

void smt_solver_baset::set_array_iface(std::unique_ptr<array_convt> iface)
{
  set_array_iface(iface.get());
  owned_array_api = std::move(iface);
}

void smt_solver_baset::set_fp_conv(std::unique_ptr<fp_convt> iface)
{
  set_fp_conv(iface.get());
  owned_fp_api = std::move(iface);
}

void smt_solver_baset::set_ra_conv(ra_apit *iface)
{
  assert(ra_api == nullptr && "set_ra_conv should only be called once");
  ra_api = iface;
}

void smt_solver_baset::delete_all_asts()
{
  // Erase all the remaining asts in the live ast vector.
  for (const auto *ast : live_asts)
    delete ast;
  live_asts.clear();
}

smt_astt smt_solver_baset::int_shift_power(const expr2tc &count)
{
  // The table stops at 2^63, so a constant count uses the exact power
  // (#11173). A symbolic count keeps the table, whose entries past 63 are
  // unconstrained: a power of one would be a nonlinear term every shift
  // carried. So does a negative or huge constant count.
  if (is_constant_int2t(count))
  {
    const BigInt &k = to_constant_int2t(count).value;
    if (k >= 0 && k <= 65536)
      return mk_smt_int(power(2, k));
  }
  return int_shift_op_array->select(this, count);
}

/// The largest power of two that divides the nonzero integer @p v.
static BigInt lowest_set_bit(const BigInt &v)
{
  BigInt bit = 1;
  while (v % (bit * 2) == 0)
    bit *= 2;
  return bit;
}

smt_astt smt_solver_baset::int_and_constant(smt_astt a, const BigInt &mask)
{
  constexpr unsigned max_runs = 8;
  smt_astt result = mk_smt_int(BigInt(0));
  BigInt rest = mask;
  for (unsigned runs = 0; rest != 0; ++runs)
  {
    if (runs == max_runs)
      return nullptr;
    // A run of ones 2^hi - 2^lo selects a mod 2^hi - a mod 2^lo. Adding 2^lo
    // carries the run into 2^hi, or into 0 for the sign bits of a negative.
    const BigInt low = lowest_set_bit(rest);
    result = mk_sub(result, mk_mod(a, mk_smt_int(low)));
    rest += low;
    if (rest == 0)
      return mk_add(result, a);
    const BigInt high = lowest_set_bit(rest);
    result = mk_add(result, mk_mod(a, mk_smt_int(high)));
    rest -= high;
  }
  return result;
}

smt_astt smt_solver_baset::int_constant_bitop(
  const expr2tc &expr,
  const std::vector<smt_astt> &args)
{
  const unsigned constant = is_constant_int2t(*expr->get_sub_expr(0)) ? 0 : 1;
  const expr2tc &mask = *expr->get_sub_expr(constant);
  if (!is_constant_int2t(mask))
    return nullptr;

  smt_astt a = args[1 - constant];
  smt_astt m = args[constant];
  smt_astt both = int_and_constant(a, to_constant_int2t(mask).value);
  if (!both || is_bitand2t(expr))
    return both;
  // a + m counts the common bits twice: | keeps them once, ^ drops them.
  smt_astt either = mk_sub(mk_add(a, m), both);
  return is_bitor2t(expr) ? either : mk_sub(either, both);
}

smt_astt smt_solver_baset::convert_bitop(
  const expr2tc &expr,
  const std::vector<smt_astt> &args)
{
  if (int_encoding)
    if (smt_astt a = int_constant_bitop(expr, args))
      return a;
  if (is_bitand2t(expr))
    return mk_bvand(args[0], args[1]);
  return is_bitor2t(expr) ? mk_bvor(args[0], args[1])
                          : mk_bvxor(args[0], args[1]);
}

void smt_solver_baset::smt_post_init()
{
  boolean_sort = mk_bool_sort();

  init_addr_space_array();

  if (int_encoding)
  {
    std::vector<expr2tc> power_array_data;
    uint64_t pow;
    unsigned int count = 0;
    type2tc powarr_elemt = get_uint_type(64);
    for (pow = 1ULL; count < 64; pow <<= 1, count++)
      power_array_data.push_back(constant_int2tc(powarr_elemt, BigInt(pow)));

    type2tc power_array_type =
      array_type2tc(powarr_elemt, gen_ulong(64), false);

    expr2tc power_array = constant_array2tc(power_array_type, power_array_data);
    int_shift_op_array = convert_ast(power_array);
  }

  ptr_foo_inited = true;
}

void smt_solver_baset::push_ctx()
{
  // Asserted here, they are shared by every solve in a nested context.
  assert_lazy_ties();
  define_flattened_lambdas();

  // Any context change can change the model; drop memoised l_get values.
  l_get_cache.clear();
  get_ast_cache.clear();

  tuple_api->push_tuple_ctx();
  array_api->push_array_ctx();

  addr_space_data.push_back(addr_space_data.back());
  addr_space_sym_num.push_back(addr_space_sym_num.back());
  pointer_logic.push_back(pointer_logic.back());
  renumber_map.push_back(renumber_map.back());
  valid_objects_sym_stack.push_back(current_valid_objects_sym);

  live_asts_sizes.push_back(live_asts.size());

  ctx_level++;
}

/** Replace all occurrences of the named symbol @p lhs with @p replacement
 *  throughout @p body (in-place). */
static void replace_name_in_body(
  const expr2tc &lhs,
  const expr2tc &replacement,
  expr2tc &body)
{
  assert(is_symbol2t(lhs));
  if (is_symbol2t(body))
  {
    if (to_symbol2t(body).thename == to_symbol2t(lhs).thename)
      body = replacement;
    return;
  }
  body->Foreach_operand([&lhs, &replacement](expr2tc &e) {
    replace_name_in_body(lhs, replacement, e);
  });
}

/** Build a struct whose leaf members are fresh scalar symbols, appending the
 *  leaves to @p leaves. A solver that flattens tuples cannot bind a struct
 *  directly, so a quantifier binds the leaves instead. */
static expr2tc make_bound_struct(
  const type2tc &type,
  size_t &counter,
  std::vector<expr2tc> &leaves)
{
  if (!is_struct_type(type))
  {
    expr2tc leaf =
      symbol2tc(type, fmt::format("__ESBMC_quantifier_{}", counter++));
    leaves.push_back(leaf);
    return leaf;
  }
  std::vector<expr2tc> members;
  for (const type2tc &member_type : to_struct_type(type).members)
    members.push_back(make_bound_struct(member_type, counter, leaves));
  return constant_struct2tc(type, members);
}

/** Recursively expand any symbol in @p e that is a key in @p defs, replacing
 *  it with (a clone of) its associated forall/exists expression.  This
 *  inlines nested quantifier bodies so that replace_name_in_body can
 *  substitute the outer bound variable into their predicates. */
static void expand_quantifier_defs_in(
  expr2tc &e,
  const std::unordered_map<irep_idt, expr2tc, irep_id_hash> &defs)
{
  if (is_symbol2t(e))
  {
    auto it = defs.find(to_symbol2t(e).thename);
    if (it != defs.end())
    {
      e = it->second->clone();
      expand_quantifier_defs_in(e, defs);
    }
    return;
  }
  e->Foreach_operand(
    [&defs](expr2tc &sub) { expand_quantifier_defs_in(sub, defs); });
}

/* Drop the entries made at or above @p level and reopen those it closed. */
template <class T>
static void pop_entries(
  std::vector<T> &entries,
  unsigned int level,
  std::optional<unsigned int> T::*mark)
{
  std::erase_if(entries, [level](const T &e) { return e.level >= level; });
  for (T &e : entries)
    if (e.*mark && *(e.*mark) >= level)
      (e.*mark).reset();
}

void smt_solver_baset::pop_ctx()
{
  // Any context change can change the model; drop memoised l_get values.
  l_get_cache.clear();
  get_ast_cache.clear();

  // Erase everything in caches added in the current context level. Everything
  // before the push is going to disappear.
  smt_cachet::nth_index<1>::type &cache_numindex = smt_cache.get<1>();
  cache_numindex.erase(ctx_level);

  // Drop Ackermann-fallback history recorded at this level; pop_ctx is about to
  // delete the asts those entries point at (see below), so they must not be
  // referenced by a later application of the same function.
  for (auto it = uf_ackermann_history.begin();
       it != uf_ackermann_history.end();)
  {
    auto &entries = it->second;
    std::erase_if(entries, [this](const uf_ackermann_entry &e) {
      return e.level >= ctx_level;
    });
    it = entries.empty() ? uf_ackermann_history.erase(it) : std::next(it);
  }

  std::erase_if(ptr_flatten_history, [this](const ptr_flatten_entry &e) {
    return e.level >= ctx_level;
  });
  std::erase_if(flattened_lambdas, [this](const flattened_lambda &l) {
    return l.level >= ctx_level;
  });
  for (flattened_lambda &l : flattened_lambdas)
    std::erase_if(
      l.defined, [this](const auto &kv) { return kv.second >= ctx_level; });
  std::erase_if(
    fp_bits, [this](const auto &kv) { return kv.second.second >= ctx_level; });
  ir_ieee_api->pop_nan_payloads(ctx_level);
  std::erase_if(stored_fp_bits, [this](const auto &kv) {
    return kv.second.second >= ctx_level;
  });
  std::erase_if(int_mode_fp_bits_of, [this](const auto &kv) {
    return kv.second.second >= ctx_level;
  });
  std::erase_if(int_mode_fp_constants, [this](const auto &c) {
    return c.level >= ctx_level;
  });
  std::erase_if(
    flattened, [this](const auto &kv) { return kv.second.level >= ctx_level; });
  for (auto &[value, flattens] : flattened_values)
    std::erase_if(
      flattens, [this](const auto &f) { return f.first >= ctx_level; });
  std::erase_if(
    flattened_values, [](const auto &kv) { return kv.second.empty(); });
  std::erase_if(
    ptr_flow, [this](const auto &kv) { return kv.second.first >= ctx_level; });
  std::erase_if(stored_pointer_bits, [this](const auto &kv) {
    return kv.second.second >= ctx_level;
  });
  std::erase_if(pointer_address_bytes, [this](const auto &kv) {
    return kv.second.level >= ctx_level;
  });
  if (invalid_tied_at && *invalid_tied_at >= ctx_level)
    invalid_tied_at.reset();
  if (base_addrspace_read_at && *base_addrspace_read_at >= ctx_level)
    base_addrspace_read_at.reset();
  pop_entries(addrspace_stores, ctx_level, &addrspace_storet::asserted_at);
  pop_entries(int_to_ptr_objects, ctx_level, &int_to_ptr_objectt::closed_at);
  pop_entries(object_layouts, ctx_level, &object_layoutt::laid_out_at);
  std::erase_if(heap_allocations, [this](const heap_allocationt &a) {
    return a.level >= ctx_level;
  });
  if (heap_freed_at && *heap_freed_at >= ctx_level)
    heap_freed_at.reset();
  pop_entries(lazy_layouts, ctx_level, &lazy_layoutt::asserted_at);
  pop_entries(lazy_ties, ctx_level, &lazy_tiet::asserted_at);
  if (layout_needed_at && *layout_needed_at >= ctx_level)
    layout_needed_at.reset();
  pop_entries(ptr_eq_sites, ctx_level, &ptr_eq_sitet::closed_at);
  pop_pointer_provenance();

  pointer_logic.pop_back();
  addr_space_sym_num.pop_back();
  addr_space_data.pop_back();
  renumber_map.pop_back();
  current_valid_objects_sym = valid_objects_sym_stack.back();
  valid_objects_sym_stack.pop_back();

  ctx_level--;

  // Go through all the asts created since the last push and delete them.

  for (unsigned int idx = live_asts_sizes.back(); idx < live_asts.size(); idx++)
    delete live_asts[idx];

  // And reset the storage back to that point.
  live_asts.resize(live_asts_sizes.back());
  live_asts_sizes.pop_back();

  array_api->pop_array_ctx();
  tuple_api->pop_tuple_ctx();
}

smt_astt smt_solver_baset::convert_extract(const extract2t &ex)
{
  smt_astt a = convert_ast(ex.from);
  const unsigned width = ex.upper - ex.lower + 1;
  if (ex.from->type->get_width() == width)
    return a;
  if (!int_encoding)
    return mk_extract(a, ex.upper, ex.lower);

  // Bits [upper:lower] of a are (a div 2^lower) mod 2^width. Euclidean div and
  // mod make this read a negative value's two's complement bits, e.g. bits
  // [3:1] of -5 (0b11111011) are 0b101 = 5: -5 div 2 = -3, -3 mod 8 = 5.
  // Truncating division would give -2 and then 6.
  smt_astt shifted = mk_div(a, mk_smt_int(BigInt::power2(ex.lower)));
  return mk_mod(shifted, mk_smt_int(BigInt::power2(width)));
}

smt_astt smt_solver_baset::convert_concat_int_mode(
  smt_astt left_ast,
  smt_astt right_ast,
  const expr2tc &expr)
{
  const concat2t &concat_expr = to_concat2t(expr);

  // Get the widths of the operands
  unsigned int left_width = concat_expr.side_1->type->get_width();
  unsigned int right_width = concat_expr.side_2->type->get_width();
  unsigned int result_width = left_width + right_width;

  // Create the result type
  type2tc result_type = get_uint_type(result_width);

  // Convert concatenation to mathematical operations:
  // result = left * (2^right_width) + right

  // Calculate 2^right_width
  BigInt multiplier = BigInt(1);
  for (unsigned int i = 0; i < right_width; i++)
    multiplier = multiplier * BigInt(2);

  // Create the multiplier constant
  expr2tc multiplier_expr = constant_int2tc(result_type, multiplier);
  smt_astt multiplier_ast = convert_ast(multiplier_expr);

  // Convert operands to the result type if needed
  smt_astt left_converted = left_ast;
  smt_astt right_converted = right_ast;

  if (concat_expr.side_1->type->get_width() != result_width)
  {
    expr2tc left_extended = typecast2tc(result_type, concat_expr.side_1);
    left_converted = convert_ast(left_extended);
  }

  if (concat_expr.side_2->type->get_width() != result_width)
  {
    expr2tc right_extended = typecast2tc(result_type, concat_expr.side_2);
    right_converted = convert_ast(right_extended);
  }

  // Perform left * multiplier
  smt_astt shifted_left = mk_mul(left_converted, multiplier_ast);

  // Add the right operand: (left * 2^right_width) + right
  smt_astt result = mk_add(shifted_left, right_converted);

  return result;
}

static bool is_infinite_array_type(const type2tc &type)
{
  return is_array_type(type) && to_array_type(type).size_is_infinite;
}

/* An infinite array of arrays of scalars. */
static bool is_nested_infinite_array(const type2tc &type)
{
  if (!is_infinite_array_type(type))
    return false;
  type2tc elem = to_array_type(type).subtype;
  if (!is_array_type(elem))
    return false;
  while (is_array_type(elem))
    elem = to_array_type(elem).subtype;
  return is_bool_type(elem) || is_bv_type(elem);
}

void smt_solver_baset::define(const expr2tc &expr)
{
  const equality2t &eq = to_equality2t(expr);
  const type2tc &t = eq.side_1->type;
  const bool scalar = is_bool_type(t) || is_bv_type(t) || is_floatbv_type(t);
  const bool converted = smt_cache.find(eq.side_1) != smt_cache.end();
  // Aggregates need the flatteners' assign; a symbol already in use would
  // otherwise stay free.
  if (!scalar || converted)
  {
    convert_assign(expr);
    return;
  }
  smt_astt value = convert_ast(eq.side_2);
  smt_cache.insert({eq.side_1, value, ctx_level});
}

smt_astt smt_solver_baset::convert_assign(const expr2tc &expr)
{
  const equality2t &eq = to_equality2t(expr);

  // Record forall/exists assignments so nested quantifier handlers can
  // inline the inner body before substituting the outer bound variable.
  if (
    is_symbol2t(eq.side_1) &&
    (is_forall2t(eq.side_2) || is_exists2t(eq.side_2)))
    forall_defs_[to_symbol2t(eq.side_1).thename] = eq.side_2;

  // Bitwuzla cannot decide an equality over constant arrays of arrays, so bind
  // the symbol to its value instead of asserting that they are equal.
  if (
    is_nested_infinite_array(eq.side_1->type) &&
    smt_cache.find(eq.side_1) == smt_cache.end())
  {
    smt_astt value = convert_ast(eq.side_2);
    smt_cache.insert({eq.side_1, value, ctx_level});
    return value;
  }

  smt_astt side1 = convert_ast(eq.side_1); // LHS
  smt_astt side2 = convert_ast(eq.side_2); // RHS
  side2->assign(this, side1);

  if (auto it = fp_bits.find(side2); it != fp_bits.end())
    fp_bits.insert({side1, {it->second.first, ctx_level}});

  if (is_floatbv_type(eq.side_1))
  {
    const unsigned width = eq.side_1->type->get_width();
    if (
      auto it = int_mode_fp_bits_of.find({ir_ieee_api->payload(side2), width});
      it != int_mode_fp_bits_of.end())
      int_mode_fp_bits_of.insert(
        {{ir_ieee_api->payload(side1), width}, {it->second.first, ctx_level}});
  }

  if (
    is_symbol2t(eq.side_1) && is_with2t(eq.side_2) && is_array_type(eq.side_1))
  {
    const with2t &with = to_with2t(eq.side_2);
    const type2tc &subtype = to_array_type(eq.side_1->type).subtype;
    if (is_floatbv_type(subtype))
      if (
        auto it = fp_bits.find(convert_ast(with.update_value));
        it != fp_bits.end())
        stored_fp_bits.try_emplace(
          index2tc(subtype, eq.side_1, with.update_field),
          it->second.first,
          ctx_level);
  }

  // Put that into the smt cache, thus preserving the value of the assigned
  // symbols. IMPORTANT: the cache is now a fundamental part of how some
  // flatteners work, in that one can choose to create a set of expressions and
  // their ASTs, then store them in the cache, rather than have a more
  // sophisticated conversion.
  smt_cache.insert({eq.side_1, side2, ctx_level});

  // Propagate ir-ieee interval metadata from RHS to LHS SSA variable so
  // that get_interval() lookups on the LHS variable find the stored interval
  // for compositional lifting.
  ir_ieee_api->propagate_interval(side1, side2);
  ir_ieee_api->propagate_rounding(side1, side2);
  ir_ieee_api->propagate_nan_pred(side1, side2);
  ir_ieee_api->propagate_neg_zero_pred(side1, side2);

  return side2;
}

// The expr_ids whose operands convert_ast_node() does not convert up front.
static bool skips_operand_conversion(expr2t::expr_ids id)
{
  switch (id)
  {
  case expr2t::with_id:
  case expr2t::constant_array_id:
  case expr2t::constant_vector_id:
  case expr2t::constant_array_of_id:
  case expr2t::index_id:
  case expr2t::address_of_id:
  case expr2t::ieee_add_id:
  case expr2t::ieee_sub_id:
  case expr2t::ieee_mul_id:
  case expr2t::ieee_div_id:
  case expr2t::ieee_rem_id:
  case expr2t::ieee_fma_id:
  case expr2t::ieee_sqrt_id:
  case expr2t::pointer_offset_id:
  case expr2t::pointer_object_id:
  case expr2t::pointer_capability_id:
  case expr2t::array_lambda_id:
    return true;
  default:
    return false;
  }
}

// An --ir-ieee quotient of two ints is encoded whole, without its rounding in
// the wide format.
static bool converts_operands(const expr2tc &expr, bool ir_ieee)
{
  return !skips_operand_conversion(expr->expr_id) &&
         !(ir_ieee && ir_ieee_convt::int_quotient(expr));
}

// Returns true when convert_ast_node() would recurse into expr's operands
// via the default operand walk. Vector-typed nodes take dedicated rewrite
// paths.
static bool walks_operands(const expr2tc &expr, bool ir_ieee)
{
  return !is_vector_type(expr) && converts_operands(expr, ir_ieee);
}

smt_astt smt_solver_baset::convert_ast(const expr2tc &expr)
{
  // Fast path: a hit returns without building a worklist. convert_ast_node
  // re-enters convert_ast for every operand/sub-expression it converts, and on
  // the warmed post-order path those re-entrant calls are guaranteed hits;
  // checking the cache up front keeps them O(1) instead of paying a worklist
  // allocation per call.
  if (auto hit = smt_cache.find(expr); hit != smt_cache.end())
    return hit->ast;

  // Warm the cache bottom-up with an explicit-stack post-order walk so that
  // the per-node body (convert_ast_node) never has to recurse through a long
  // chain of operands. This keeps deeply left-nested associative expressions
  // (e.g. a disjunction of tens of thousands of clauses) from overflowing the
  // C++ stack: each node's operands are already converted by the time we
  // convert the node itself. We only descend through nodes whose operands the
  // body would actually convert (walks_operands), so the cache contents match
  // exactly what recursive conversion would have produced.
  std::vector<std::pair<expr2tc, bool>> stack; // (node, children_pushed)
  stack.emplace_back(expr, false);

  while (!stack.empty())
  {
    // Copy out of the stack: emplace_back below may reallocate, so we must not
    // hold a reference into the vector across a push.
    const expr2tc node = stack.back().first;
    const bool expanded = stack.back().second;

    if (smt_cache.find(node) != smt_cache.end())
    {
      stack.pop_back();
      continue;
    }

    if (!expanded && walks_operands(node, ir_ieee))
    {
      stack.back().second = true;
      // Push operands in reverse so they pop (and convert) left-to-right,
      // matching the recursive foreach_operand order — fresh-symbol numbering
      // and cache-insertion order then stay identical to recursive conversion.
      // get_sub_expr() visits the same slots in the same order as
      // foreach_operand (both fold over K::fields), so no operand is skipped.
      const size_t n = node->get_num_sub_exprs();
      for (size_t i = n; i-- > 0;)
      {
        // Optional operand slots are nil for some kinds (sideeffect2t's
        // operand and size); pushing one hashes a null container below.
        const expr2tc *sub = node->get_sub_expr(i);
        if (sub == nullptr || is_nil_expr(*sub))
          continue;
        stack.emplace_back(*sub, false);
      }
      continue;
    }

    // All operands (if any) are cached now: convert this node. Some
    // convert_ast_node paths return early without populating the cache
    // themselves (e.g. they tail-call convert_ast on a rewritten expr), so we
    // must record the result here — later iterations and the final lookup rely
    // on every converted node being present in the cache.
    smt_astt a = abstract_nonlinear(node);
    if (!a)
      a = convert_ast_node(node);
    if (smt_cache.find(node) == smt_cache.end())
      smt_cache.insert(smt_cache_entryt{node, a, ctx_level});
    stack.pop_back();
  }

  return smt_cache.find(expr)->ast;
}

smt_astt smt_solver_baset::convert_ieee_arith_2op(const expr2tc &expr)
{
  assert(is_floatbv_type(expr));

  if (int_encoding)
    switch (expr->expr_id)
    {
    case expr2t::ieee_add_id:
      return ir_ieee_api->encode_ieee_add(expr);
    case expr2t::ieee_sub_id:
      return ir_ieee_api->encode_ieee_sub(expr);
    case expr2t::ieee_mul_id:
      return ir_ieee_api->encode_ieee_mul(expr);
    case expr2t::ieee_div_id:
      return ir_ieee_api->encode_ieee_div(expr);
    default:
      assert(expr->expr_id == expr2t::ieee_rem_id);
      return ir_ieee_api->encode_ieee_rem(expr);
    }

  /* ESBMC_DEFINE_IEEE_ARITH_2OP fixes the field order for the whole family:
   * rounding mode first, then the two values. Convert in that order, which is
   * the order the per-op arms this replaced produced (three conversions as
   * call arguments, evaluated right-to-left by GCC). The solver hashes and
   * searches on node creation order, so converting operands first leaves the
   * formula equivalent but reshuffled: it cost nn-tanh_5_unsafe 29s -> 275s. */
  smt_astt rm = convert_rounding_mode(*expr->get_sub_expr(0));
  smt_astt side_2 = convert_ast(*expr->get_sub_expr(2));
  smt_astt side_1 = convert_ast(*expr->get_sub_expr(1));

  switch (expr->expr_id)
  {
  case expr2t::ieee_add_id:
    return fp_api->mk_smt_fpbv_add(side_1, side_2, rm);
  case expr2t::ieee_sub_id:
    return fp_api->mk_smt_fpbv_sub(side_1, side_2, rm);
  case expr2t::ieee_mul_id:
    return fp_api->mk_smt_fpbv_mul(side_1, side_2, rm);
  case expr2t::ieee_div_id:
    return fp_api->mk_smt_fpbv_div(side_1, side_2, rm);
  default:
    assert(expr->expr_id == expr2t::ieee_rem_id);
    /* fp.rem is exact; the node's rounding_mode is plumbing only. */
    return fp_api->mk_smt_fpbv_rem(side_1, side_2);
  }
}

smt_astt smt_solver_baset::convert_eq(
  const expr2tc &side1,
  const expr2tc &side2,
  smt_astt a1,
  smt_astt a2)
{
  if (is_pointer_type(side1) && is_pointer_type(side2))
    return convert_ptr_eq(side1, side2);
  if (is_floatbv_type(side1) && is_floatbv_type(side2) && !int_encoding)
    return fp_api->mk_smt_fpbv_eq(a1, a2);
  return a1->eq(this, a2);
}

/// k when a / b divides by the constant b = 2^k with 0 < k < w-1, w the
/// width of both operands, otherwise 0.
static unsigned
sdiv_pow2_exponent(const expr2tc &divisor, smt_astt a, smt_astt b)
{
  const unsigned w = a->sort->get_data_width();
  if (!is_constant_int2t(divisor) || b->sort->get_data_width() != w)
    return 0;
  const BigInt &v = to_constant_int2t(divisor).value;
  unsigned k = 1;
  BigInt p = 2;
  for (; p < v; p *= 2)
    ++k;
  return p == v && k + 1 < w ? k : 0;
}

/// a + 2^k - 1 for negative a, a otherwise: the bias that makes an
/// arithmetic shift by k (0 < k < w-1) round toward zero, so signed / and %
/// by 2^k need no divider (#9224).
static smt_astt sdiv_pow2_biased(smt_solver_baset &s, smt_astt a, unsigned k)
{
  const unsigned w = a->sort->get_data_width();
  smt_astt sign = s.mk_bvashr(a, s.mk_smt_bv(BigInt(w - 1), a->sort));
  return s.mk_bvadd(a, s.mk_bvlshr(sign, s.mk_smt_bv(BigInt(w - k), a->sort)));
}

static smt_astt
mk_sdiv(smt_solver_baset &s, const expr2tc &divisor, smt_astt a, smt_astt b)
{
  const unsigned k = sdiv_pow2_exponent(divisor, a, b);
  if (!k)
    return s.mk_bvsdiv(a, b);
  return s.mk_bvashr(
    sdiv_pow2_biased(s, a, k), s.mk_smt_bv(BigInt(k), a->sort));
}

smt_astt smt_solver_baset::convert_ast_node(const expr2tc &expr)
{
  if (auto hit = smt_cache.find(expr); hit != smt_cache.end())
    return hit->ast;

  // A sizeof(T) node lowers to its eagerly-computed byte-size value.
  // do_simplify normally folds it away, but under --no-simplify it survives to
  // here, so lower it explicitly rather than hitting the unrecognised-format
  // abort (esbmc/esbmc#5337).
  if (is_sizeof2t(expr))
    return convert_ast(to_sizeof2t(expr).value);
  /* Vectors!
   *
   * Here we need special attention for Vectors, because of the way
   * they are encoded, an vector expression can reach here with binary
   * operations that weren't done.
   *
   * The simplification module take care of all the operations, but if
   * for some reason we would like to run ESBMC without simplifications
   * then we need to apply it here.
   */
  if (is_vector_type(expr))
  {
    if (is_neg2t(expr))
    {
      return convert_ast(
        distribute_vector_operation(expr->expr_id, to_neg2t(expr).value));
    }
    if (is_bitnot2t(expr))
    {
      return convert_ast(
        distribute_vector_operation(expr->expr_id, to_bitnot2t(expr).value));
    }

    switch (expr->expr_id)
    {
    case expr2t::ieee_add_id:
    case expr2t::ieee_sub_id:
    case expr2t::ieee_mul_id:
    case expr2t::ieee_div_id:
    case expr2t::ieee_rem_id:
      return convert_ast(distribute_vector_operation(
        expr->expr_id,
        *expr->get_sub_expr(1),   // side_1
        *expr->get_sub_expr(2),   // side_2
        *expr->get_sub_expr(0))); // rounding_mode
    case expr2t::add_id:
    case expr2t::sub_id:
    case expr2t::mul_id:
    case expr2t::div_id:
    case expr2t::modulus_id:
    case expr2t::bitand_id:
    case expr2t::bitor_id:
    case expr2t::bitxor_id:
    case expr2t::shl_id:
    case expr2t::ashr_id:
    case expr2t::lshr_id:
      return convert_ast(distribute_vector_operation(
        expr->expr_id, *expr->get_sub_expr(0), *expr->get_sub_expr(1)));
    default:
      break;
    }
  }

  // The converted operands, args[i] for sub-expression i, or none for a kind
  // that converts its own. The arms below only read them: an arm that needs
  // another AST builds it in a local (#7473).
  const std::vector<smt_astt> args = [&] {
    std::vector<smt_astt> ops;
    if (converts_operands(expr, ir_ieee))
    {
      ops.reserve(expr->get_num_sub_exprs());
      expr->foreach_operand(
        [this, &ops](const expr2tc &e) { ops.push_back(convert_ast(e)); });
      assert(ops.size() == expr->get_num_sub_exprs());
    }
    ir_ieee_api->uncarry_compared(expr, ops);
    return ops;
  }();
  ir_ieee_api->assert_monotone_rounding(expr, args);

  smt_astt a;
  switch (expr->expr_id)
  {
  case expr2t::constant_int_id:
  case expr2t::constant_fixedbv_id:
  case expr2t::constant_floatbv_id:
  case expr2t::constant_bool_id:
  case expr2t::symbol_id:
    a = convert_terminal(expr);
    break;
  case expr2t::constant_string_id:
  {
    const constant_string2t &str = to_constant_string2t(expr);
    expr2tc newarr = str.to_array();
    a = convert_ast(newarr);
    break;
  }
  case expr2t::constant_struct_id:
  {
    a = tuple_api->tuple_create(expr);
    break;
  }
  case expr2t::constant_union_id:
  {
    // Get size
    const constant_union2t &cu = to_constant_union2t(expr);
    const std::vector<expr2tc> &dt_memb = cu.datatype_members;
    expr2tc src_expr =
      dt_memb.empty() ? gen_zero(get_uint_type(0)) : dt_memb[0];
#ifndef NDEBUG
    if (!cu.init_field.empty())
    {
      const union_type2t &ut = to_union_type(expr->type);
      unsigned c =
        struct_union_get_component_number(expr->type, cu.init_field).value();
      /* Can only initialize unions by expressions of same type as init_field */
      assert(src_expr->type->type_id == ut.members[c]->type_id);
    }
#endif
    const unsigned bits = type_byte_size_bits(expr->type).to_uint64();
    const unsigned mem_bits = type_byte_size_bits(src_expr->type).to_uint64();
    a = convert_ast(typecast2tc(
      get_uint_type(bits),
      union_bits_of_member(
        bitcast2tc(get_uint_type(mem_bits), src_expr), bits)));
    break;
  }
  case expr2t::constant_vector_id:
  {
    a = array_create(expr);
    break;
  }
  case expr2t::constant_array_id:
  case expr2t::constant_array_of_id:
  {
    const array_type2t &arr = to_array_type(expr->type);
    if (!array_api->can_init_infinite_arrays && arr.size_is_infinite)
    {
      smt_sortt sort = convert_sort(expr->type);

      // Don't honor inifinite sized array initializers. Modelling only.
      // If we have an array of tuples and no tuple support, use tuple_fresh.
      // Otherwise, mk_fresh.
      if (is_tuple_ast_type(arr.subtype))
        a = tuple_api->tuple_fresh(sort);
      else
        a = mk_fresh(sort, "inf_array", convert_sort(arr.subtype));
      break;
    }

    if (is_struct_type(arr.subtype) || is_pointer_type(arr.subtype))
    {
      // Domain sort may be mesed with:
      smt_sortt domain = mk_int_bv_sort(
        int_encoding ? config.ansi_c.int_width
                     : array_domain_width_or_word_size(arr));

      a = tuple_array_create_despatch(expr, domain);
    }
    else
      a = array_create(expr);
    break;
  }
  case expr2t::add_id:
  {
    const add2t &add = to_add2t(expr);
    if (
      is_pointer_type(expr->type) || is_pointer_type(add.side_1) ||
      is_pointer_type(add.side_2))
    {
      a = convert_pointer_arith(expr, expr->type);
    }
    else if (int_encoding)
    {
      a = mk_add(args[0], args[1]);
    }
    else
    {
      a = mk_bvadd(args[0], args[1]);
    }
    break;
  }
  case expr2t::sub_id:
  {
    const sub2t &sub = to_sub2t(expr);
    if (
      is_pointer_type(expr->type) || is_pointer_type(sub.side_1) ||
      is_pointer_type(sub.side_2))
    {
      a = convert_pointer_arith(expr, expr->type);
    }
    else if (int_encoding)
    {
      a = mk_sub(args[0], args[1]);
    }
    else
    {
      a = mk_bvsub(args[0], args[1]);
    }
    break;
  }
  case expr2t::mul_id:
  {
    // Fixedbvs are handled separately
    if (is_fixedbv_type(expr) && !int_encoding)
    {
      auto mul = to_mul2t(expr);
      auto fbvt = to_fixedbv_type(mul.type);

      unsigned int fraction_bits = fbvt.width - fbvt.integer_bits;

      smt_astt side_1 = mk_sign_ext(args[0], fraction_bits);
      smt_astt side_2 = mk_sign_ext(args[1], fraction_bits);

      a = mk_bvmul(side_1, side_2);
      a = mk_extract(a, fbvt.width + fraction_bits - 1, fraction_bits);
    }
    else if (int_encoding)
    {
      a = mk_mul(args[0], args[1]);
    }
    else
    {
      a = mk_bvmul(args[0], args[1]);
    }
    break;
  }
  case expr2t::div_id:
  {
    auto d = to_div2t(expr);

    // Fixedbvs are handled separately
    if (is_fixedbv_type(expr) && !int_encoding)
    {
      auto fbvt = to_fixedbv_type(d.type);

      unsigned int fraction_bits = fbvt.width - fbvt.integer_bits;

      smt_astt side_2 = mk_sign_ext(args[1], fraction_bits);

      smt_astt zero = mk_smt_bv(BigInt(0), fraction_bits);
      smt_astt side_1 = mk_concat(args[0], zero);

      // Sorts.
      a = mk_bvsdiv(side_1, side_2);
      a = mk_extract(a, fbvt.width - 1, 0);
    }
    else if (int_encoding)
    {
      a = mk_truncated_div(d.type, args[0], args[1]);
    }
    else if (is_unsignedbv_type(d.side_1) && is_unsignedbv_type(d.side_2))
    {
      a = mk_bvudiv(args[0], args[1]);
    }
    else
    {
      assert(is_signedbv_type(d.side_1) && is_signedbv_type(d.side_2));
      a = mk_sdiv(*this, d.side_2, args[0], args[1]);
    }
    break;
  }
  case expr2t::ieee_add_id:
  case expr2t::ieee_sub_id:
  case expr2t::ieee_mul_id:
  case expr2t::ieee_div_id:
  case expr2t::ieee_rem_id:
    a = convert_ieee_arith_2op(expr);
    break;
  case expr2t::ieee_fma_id:
  {
    assert(is_floatbv_type(expr));
    if (int_encoding)
      a = ir_ieee_api->encode_ieee_fma(expr);
    else
      a = fp_api->mk_smt_fpbv_fma(
        convert_ast(to_ieee_fma2t(expr).value_1),
        convert_ast(to_ieee_fma2t(expr).value_2),
        convert_ast(to_ieee_fma2t(expr).value_3),
        convert_rounding_mode(to_ieee_fma2t(expr).rounding_mode));
    break;
  }
  case expr2t::ieee_sqrt_id:
  {
    assert(is_floatbv_type(expr));
    if (int_encoding)
    {
      smt_astt operand = ir_ieee_api->arith_operand(to_ieee_sqrt2t(expr).value);
      const floatbv_type2t &fbv_type = to_floatbv_type(expr->type);
      const expr2tc &rounding_mode = to_ieee_sqrt2t(expr).rounding_mode;

      // Two fresh reals are introduced:
      //
      //   sqrt_pos  (tagged "ra_sqrt::")   — for operand >= 0.
      //     Pinned by the guarded quadratic:
      //       operand >= 0  →  sqrt_pos >= 0  ∧  sqrt_pos² = operand
      //     The enclosure is applied to this symbol only.
      //
      //   sqrt_nan  (tagged "ra_sqrt_nan::")  — for operand < 0.
      //     Completely unconstrained.  Models the IEEE 754 NaN result
      //     without making the formula inconsistent.
      //
      // The publicly returned result is  ite(operand >= 0, sqrt_pos, sqrt_nan).
      // This ensures that for negative operands the enclosure constraints on
      // sqrt_pos do not propagate to the observable result.
      //
      // Under --ir-ieee, a NaN predicate  not(operand >= 0)  is stored for
      // the result so that floating-point comparisons involving this value
      // can apply IEEE 754 NaN comparison semantics (ordered comparisons
      // return false; != returns true).
      smt_sortt rs = mk_real_sort();
      smt_astt zero = mk_smt_real("0.0");
      // A NaN operand, also one read back as the NaN sentinel, takes the
      // NaN branch.
      smt_astt op_nan = ir_ieee_api->get_nan_pred(operand);
      smt_astt op_nonneg =
        mk_not(ir_ieee_api->combine_nan_preds(op_nan, mk_lt(operand, zero)));

      smt_astt sqrt_pos = mk_fresh(rs, "ra_sqrt::", nullptr);
      // operand >= 0 → sqrt_pos >= 0
      assert_ast(mk_or(mk_not(op_nonneg), mk_le(zero, sqrt_pos)));
      // operand >= 0 → sqrt_pos² = operand
      assert_ast(
        mk_or(mk_not(op_nonneg), mk_eq(mk_mul(sqrt_pos, sqrt_pos), operand)));

      // Unconstrained result used when operand < 0.
      smt_astt sqrt_nan = mk_fresh(rs, "ra_sqrt_nan::", nullptr);

      // Interval-lifted enclosure for ieee_sqrt (--ir-ieee only).
      // sqrt is monotone increasing on [0, ∞), so the exact hull is:
      //   lo_r = sqrt(iv.lo),  hi_r = sqrt(iv.hi)
      // Each bound is a fresh real pinned by the same quadratic axiom.
      bool interval_lifted = false;
      // A symbolic mode would put an Int into the nonlinear sqrt enclosure,
      // which Z3's QF_NRA fallback declines (#11956).
      if (
        options.get_bool_option("ir-ieee") && is_constant_int2t(rounding_mode))
      {
        const auto double_spec = ieee_float_spect::double_precision();
        const auto single_spec = ieee_float_spect::single_precision();
        if (
          (fbv_type.exponent == double_spec.e &&
           fbv_type.fraction == double_spec.f) ||
          (fbv_type.exponent == single_spec.e &&
           fbv_type.fraction == single_spec.f))
        {
          ir_ieee_convt::ra_interval_t iv = ir_ieee_api->get_interval(operand);

          // Fresh reals for sqrt of interval bounds.
          // Clamp bounds to zero: the RNE/RNA enclosures from prior operations
          // can make iv.lo slightly negative (by eps_abs) even when the float
          // operand is always non-negative.  sqrt is only defined for x >= 0,
          // so we tighten to max(0, iv.lo) and max(0, iv.hi).
          smt_astt iv_lo_pos = mk_ite(
            ir_ieee_api->combine_nan_preds(op_nan, mk_lt(iv.lo, zero)),
            zero,
            iv.lo);
          smt_astt iv_hi_pos = mk_ite(
            ir_ieee_api->combine_nan_preds(op_nan, mk_lt(iv.hi, zero)),
            zero,
            iv.hi);

          smt_astt lo_r = mk_fresh(rs, "ra_sqrt_lo::", nullptr);
          smt_astt hi_r = mk_fresh(rs, "ra_sqrt_hi::", nullptr);
          assert_ast(mk_le(zero, lo_r));
          assert_ast(mk_eq(mk_mul(lo_r, lo_r), iv_lo_pos));
          assert_ast(mk_le(zero, hi_r));
          assert_ast(mk_eq(mk_mul(hi_r, hi_r), iv_hi_pos));

          // Enclosure is applied to sqrt_pos, not to the final ITE result.
          // The containment assertions (ra_lo <= sqrt_pos <= ra_hi) therefore
          // do not constrain the result when operand < 0.
          std::pair<smt_astt, smt_astt> bounds = ir_ieee_api->apply_enclosure(
            sqrt_pos, lo_r, hi_r, fbv_type, rounding_mode);

          // is_int over a symbolic square root stalls Z3, so only a
          // constant operand is checked for a perfect square.
          smt_astt sqrt_is_int =
            is_constant_floatbv2t(to_ieee_sqrt2t(expr).value)
              ? mk_isint(sqrt_pos)
              : nullptr;
          smt_astt rounded = ir_ieee_api->round_to_format(
            sqrt_pos,
            sqrt_is_int,
            {},
            fbv_type,
            rounding_mode,
            ir_ieee_api->is_pos_inf_real(operand, fbv_type));
          smt_astt sqrt_result = mk_ite(op_nonneg, rounded, sqrt_nan);
          auto [lo_w, hi_w] =
            ir_ieee_api->widen_to_result(bounds.first, bounds.second, rounded);
          smt_astt map_lo = mk_ite(op_nonneg, lo_w, sqrt_result);
          smt_astt map_hi = mk_ite(op_nonneg, hi_w, sqrt_result);
          ir_ieee_api->store_interval(sqrt_result, map_lo, map_hi);
          a = sqrt_result;
          interval_lifted = true;
        }
      }
      if (!interval_lifted)
      {
        smt_astt pos_result =
          apply_ieee754_semantics(sqrt_pos, fbv_type, nullptr, rounding_mode);
        a = mk_ite(op_nonneg, pos_result, sqrt_nan);
      }
      if (ir_ieee)
      {
        ir_ieee_api->store_nan_pred(
          a,
          ir_ieee_api->combine_nan_preds(
            ir_ieee_api->get_nan_pred(operand), mk_not(op_nonneg)));
        // IEEE 754-2019 6.3: squareRoot(-0.0) is -0.0.
        ir_ieee_api->store_zero_sign(a, operand, false);
      }
    }
    else
    {
      a = fp_api->mk_smt_fpbv_sqrt(
        convert_ast(to_ieee_sqrt2t(expr).value),
        convert_rounding_mode(to_ieee_sqrt2t(expr).rounding_mode));
    }
    break;
  }
  case expr2t::modulus_id:
    a = convert_modulus(to_modulus2t(expr), args[0], args[1]);
    break;
  case expr2t::index_id:
  {
    a = convert_array_index(expr);
    break;
  }
  case expr2t::with_id:
  {
    const with2t &with = to_with2t(expr);

    // We reach here if we're with'ing a struct, not an array. Or a bool.
    if (is_struct_type(expr) || is_pointer_type(expr) || is_complex_type(expr))
    {
      unsigned int idx = get_member_name_field(expr->type, with.update_field);
      smt_astt srcval = convert_ast(with.source_value);

#ifndef NDEBUG
      // Pointer with's lower into pointer_struct tuple updates.
      const std::vector<type2tc> &members = struct_union_members(
        is_pointer_type(with.type) ? pointer_struct : with.type);
      assert(idx < members.size() && "Out of bounds with expression");
      // Base type eq examines pointer types to closely
      assert(
        (base_type_eq(members[idx], with.update_value->type, ns) ||
         (is_pointer_type(members[idx]) &&
          is_pointer_type(with.update_value))) &&
        "Assigned tuple member has type mismatch");
#endif

      a = srcval->update(this, ir_ieee_api->stored(with.update_value), idx);
    }
    else if (is_union_type(expr))
    {
      // A zero-sized union member (e.g. a Rust unit enum variant such as
      // Result's Err carrying only ()) occupies no storage, so writing it
      // leaves the union's bit representation unchanged. Encoding it via
      // get_uint_type(0) would build a degenerate 0-width bitvector that the
      // solver widens to 1 bit, producing a value one bit wider than the
      // union sort.
      const expr2tc upd = union_with_member_bits(with);
      a = is_nil_expr(upd) ? convert_ast(with.source_value)
                           : convert_ast(union_bits_with_member(
                               with.source_value,
                               upd,
                               type_byte_size_bits(expr->type).to_uint64()));
    }
    else
    {
      a = convert_array_store(expr);
    }
    break;
  }
  case expr2t::member_id:
  {
    a = convert_member(expr);
    break;
  }
  case expr2t::same_object_id:
  {
    // Two projects, then comparison.
    smt_astt object_1 = args[0]->project(this, 0);
    smt_astt object_2 = args[1]->project(this, 0);
    a = mk_eq(object_1, object_2);
    break;
  }
  case expr2t::pointer_offset_id:
  {
    const pointer_offset2t &obj = to_pointer_offset2t(expr);
    // Potentially walk through some typecasts
    const expr2tc *ptr = &obj.ptr_obj;
    while (is_typecast2t(*ptr) && !is_pointer_type(*ptr))
      ptr = &to_typecast2t(*ptr).from;

    a = convert_ast(*ptr)->project(this, 1);
    break;
  }
  case expr2t::pointer_object_id:
  {
    const pointer_object2t &obj = to_pointer_object2t(expr);
    // Potentially walk through some typecasts
    const expr2tc *ptr = &obj.ptr_obj;
    while (is_typecast2t(*ptr) && !is_pointer_type((*ptr)))
      ptr = &to_typecast2t(*ptr).from;

    a = convert_ast(*ptr)->project(this, 0);
    break;
  }
  case expr2t::pointer_capability_id:
  {
    assert(config.ansi_c.cheri);
    const pointer_capability2t &obj = to_pointer_capability2t(expr);
    // Potentially walk through some typecasts
    const expr2tc *ptr = &obj.ptr_obj;
    while (is_typecast2t(*ptr) && !is_pointer_type((*ptr)))
      ptr = &to_typecast2t(*ptr).from;

    a = convert_ast(*ptr)->project(this, 2);
    break;
  }
  case expr2t::typecast_id:
  {
    a = convert_typecast(expr);
    break;
  }
  case expr2t::nearbyint_id:
  {
    assert(is_floatbv_type(expr));
    if (int_encoding)
    {
      const nearbyint2t &ni = to_nearbyint2t(expr);
      const expr2tc &rm = ni.rounding_mode;
      smt_astt operand = convert_ast(ni.from);

      smt_astt zero = mk_smt_real("0");
      smt_astt one = mk_smt_real("1");
      smt_astt half = mk_smt_real("0.5");

      // floor(x): SMT real2int rounds toward -inf; lift back to Real.
      smt_astt floor_v = mk_int2real(mk_real2int(operand));
      // ceil(x): floor+1 unless x is already integral.
      smt_astt ceil_v =
        mk_ite(mk_isint(operand), operand, mk_add(floor_v, one));
      // Fractional part in [0,1) for all real x (also negative).
      smt_astt frac = mk_sub(operand, floor_v);

      if (smt_fp_rounding_utils::is_round_to_minus_inf(rm))
      {
        a = floor_v;
      }
      else if (smt_fp_rounding_utils::is_round_to_plus_inf(rm))
      {
        a = ceil_v;
      }
      else if (smt_fp_rounding_utils::is_round_to_zero(rm))
      {
        // Reuse existing RTZ helper; its integer result is lifted to Real.
        a = mk_int2real(round_real_to_int(operand));
      }
      else if (smt_fp_rounding_utils::is_nearest_rounding_mode(rm))
      {
        // Round half to even: tie goes to whichever of floor, floor+1 is even.
        // floor/2 is an integer iff floor is even — works for negative floors
        // too (e.g. -2/2 = -1: integer = even; -3/2 = -1.5: not integer = odd).
        smt_astt two = mk_smt_real("2");
        smt_astt floor_is_even = mk_isint(mk_div(floor_v, two));
        smt_astt tie_rte = mk_ite(floor_is_even, floor_v, mk_add(floor_v, one));
        a = mk_ite(
          mk_lt(frac, half),
          floor_v,
          mk_ite(mk_gt(frac, half), mk_add(floor_v, one), tie_rte));
      }
      else if (smt_fp_rounding_utils::is_round_to_away(rm))
      {
        // At a 0.5 tie, round toward the integer farther from zero:
        //   x >= 0: ceil is farther  -> use strict-less so tie picks ceil.
        //   x <  0: floor is farther -> use <=      so tie picks floor.
        smt_astt away_pos = mk_ite(mk_lt(frac, half), floor_v, ceil_v);
        smt_astt away_neg = mk_ite(mk_le(frac, half), floor_v, ceil_v);
        a = mk_ite(mk_le(zero, operand), away_pos, away_neg);
      }
      else
      {
        // Symbolic or unsupported rounding mode: produce an unconstrained
        // integer-valued Real (sound but non-deterministically chosen).
        smt_astt fresh = mk_fresh(mk_real_sort(), "ra_nearbyint::", nullptr);
        assert_ast(mk_isint(fresh));
        a = fresh;
      }

      if (ir_ieee)
      {
        ir_ieee_api->propagate_nan_pred(a, operand);
        // IEEE 754-2019 5.9: a zero result keeps the operand's sign.
        ir_ieee_api->store_zero_sign(a, operand, false);
      }
    }
    else
    {
      a = fp_api->mk_smt_nearbyint_from_float(
        convert_ast(to_nearbyint2t(expr).from),
        convert_rounding_mode(to_nearbyint2t(expr).rounding_mode));
    }
    break;
  }
  case expr2t::if_id:
  {
    // args holds the condition, the true value and the false value.
    a = args[1]->ite(this, args[0], args[2]);
    if (ir_ieee && is_floatbv_type(expr->type))
      ir_ieee_api->merge_preds(a, args[0], args[1], args[2]);
    break;
  }
  case expr2t::isnan_id:
  {
    a = convert_is_nan(expr);
    break;
  }
  case expr2t::isinf_id:
  {
    a = convert_is_inf(expr);
    break;
  }
  case expr2t::isnormal_id:
  {
    a = convert_is_normal(expr);
    break;
  }
  case expr2t::isfinite_id:
  {
    a = convert_is_finite(expr);
    break;
  }
  case expr2t::signbit_id:
  {
    a = convert_signbit(expr);
    break;
  }
  case expr2t::popcount_id:
  {
    a = convert_popcount(expr);
    break;
  }
  case expr2t::bswap_id:
  {
    a = convert_bswap(expr);
    break;
  }
  case expr2t::overflow_id:
  {
    a = overflow_arith(expr);
    break;
  }
  case expr2t::overflow_cast_id:
  {
    a = overflow_cast(expr);
    break;
  }
  case expr2t::overflow_neg_id:
  {
    a = overflow_neg(expr);
    break;
  }
  case expr2t::byte_extract_id:
  {
    a = convert_byte_extract(expr);
    break;
  }
  case expr2t::byte_update_id:
  {
    a = convert_byte_update(expr);
    break;
  }
  case expr2t::address_of_id:
  {
    a = convert_addr_of(expr);
    break;
  }
  case expr2t::equality_id:
  {
    /* Compare the representations directly.
     *
     * This also applies to pointer-typed expressions which are represented as
     * (object, offset) structs, i.e., two pointers compare equal iff both
     * members are the same.
     *
     * 'offset' is between 0 and the size of the object, both inclusively. This
     * is in line with what's allowed by C99 and what current GCC assumes
     * regarding the one-past the end pointer:
     *
     *   Two pointers compare equal if and only if both are null pointers, both
     *   are pointers to the same object (including a pointer to an object and a
     *   subobject at its beginning) or function, both are pointers to one past
     *   the last element of the same array object, or one is a pointer to one
     *   past the end of one array object and the other is a pointer to the
     *   start of a different array object that happens to immediately follow
     *   the first array object in the address space.
     *
     * It's not strictly what Clang does, though, but de-facto, C compilers do
     * perform optimizations based on provenance, i.e., "one past the end
     * pointers cannot alias another object" as soon as it *cannot* be proven
     * that they do. Sigh. For instance
     * <https://gcc.gnu.org/bugzilla/show_bug.cgi?id=61502> makes for a "fun"
     * read illuminating how reasoning works from a certain compiler's
     * writers' points of view.
     *
     * C++ has changed this one-past behavior in [expr.eq] to "unspecified"
     * <https://www.open-std.org/jtc1/sc22/wg21/docs/cwg_defects.html#1652>
     * and C might eventually follow the same path.
     *
     * CHERI-C semantics say that only addresses should be compared, but this
     * might also change in the future, see e.g.
     * <https://github.com/CTSRD-CHERI/llvm-project/issues/649>.
     *
     * TODO: As languages begin to differ in their pointer equality semantics,
     *       we could move pointer comparisons to symex in order to express
     *       them properly according to the input language.
     */

    auto eq = to_equality2t(expr);

    a = convert_eq(eq.side_1, eq.side_2, args[0], args[1]);
    if (
      ir_ieee && int_encoding && is_floatbv_type(eq.side_1) &&
      is_floatbv_type(eq.side_2))
      a = ir_ieee_api->apply_nan_cmp(a, args[0], args[1], false);
    break;
  }
  case expr2t::notequal_id:
  {
    // Handle all kinds of structs by inverted equality. The only that's really
    // going to turn up is pointers though.

    auto neq = to_notequal2t(expr);

    a = mk_not(convert_eq(neq.side_1, neq.side_2, args[0], args[1]));
    if (
      ir_ieee && int_encoding && is_floatbv_type(neq.side_1) &&
      is_floatbv_type(neq.side_2))
      a = ir_ieee_api->apply_nan_cmp(a, args[0], args[1], true);
    break;
  }
  case expr2t::shl_id:
  {
    const shl2t &shl = to_shl2t(expr);
    smt_astt count = args[1];
    if (shl.side_1->type->get_width() != shl.side_2->type->get_width())
      count = convert_ast(shift_count(shl.side_1, shl.side_2));

    if (int_encoding)
      a = mk_mul(args[0], int_shift_power(shl.side_2));
    else
    {
      a = mk_bvshl(args[0], count);
    }
    break;
  }
  case expr2t::ashr_id:
  {
    const ashr2t &ashr = to_ashr2t(expr);
    smt_astt count = args[1];
    if (ashr.side_1->type->get_width() != ashr.side_2->type->get_width())
      count = convert_ast(shift_count(ashr.side_1, ashr.side_2));

    if (int_encoding)
    {
      // Raise 2^shift, then divide first operand by that value. If it's
      // negative, I suspect the correct operation is to latch to -1,
      a = mk_div(args[0], int_shift_power(ashr.side_2));
    }
    else
    {
      a = mk_bvashr(args[0], count);
    }
    break;
  }
  case expr2t::lshr_id:
  {
    const lshr2t &lshr = to_lshr2t(expr);
    smt_astt count = args[1];
    if (lshr.side_1->type->get_width() != lshr.side_2->type->get_width())
      count = convert_ast(shift_count(lshr.side_1, lshr.side_2));

    if (int_encoding)
    {
      a = mk_div(args[0], int_shift_power(lshr.side_2));
    }
    else
    {
      a = mk_bvlshr(args[0], count);
    }
    break;
  }
  case expr2t::abs_id:
  {
    const abs2t &abs = to_abs2t(expr);
    if (is_unsignedbv_type(abs.value))
    {
      // No need to do anything.
      a = args[0];
    }
    else if (is_floatbv_type(abs.value) && !int_encoding)
    {
      a = fp_api->mk_smt_fpbv_abs(args[0]);
    }
    else
    {
      // Lower as `(x >= 0) ? x : -x`. The opposite-sense `(x < 0) ? -x : x`
      // is logically equivalent but bitwuzla preprocesses the `>= 0` shape
      // significantly faster. Fixes a 7x regression on
      // sv-benchmarks/c/xcsp/AllInterval-017.
      //
      // The branch-free `bvsub(bvxor(x, ashr(x, w-1)), ashr(x, w-1))`
      // form was tried (it's the canonical SMT-LIB abs encoding) and is
      // ~8x slower on AllInterval-017 under bitwuzla — the ite form
      // gives the solver a clean case-split that meshes with the
      // surrounding all-distinct + abs-difference chain, while the xor
      // form mixes the sign bit into bitvector arithmetic and seems to
      // defeat term-graph sharing in this pattern.
      expr2tc ge = greaterthanequal2tc(abs.value, gen_zero(abs.value->type));
      expr2tc neg = neg2tc(abs.value->type, abs.value);
      expr2tc ite = if2tc(abs.type, ge, abs.value, neg);

      a = convert_ast(ite);
      if (ir_ieee && is_floatbv_type(abs.value))
      {
        ir_ieee_api->propagate_nan_pred(a, args[0]);
        // abs clears the sign bit, so it never gives -0.0.
        ir_ieee_api->store_neg_zero_pred(a, mk_smt_bool(false));
      }
    }
    break;
  }
  case expr2t::cmp_three_way_id:
  {
    // C++20 spaceship `a <=> b`. Lower to the equivalent ITE chain
    // producing a comparison-category struct value:
    //   side_1 <  side_2  ->  T{-1}    (less)
    //   side_1 == side_2  ->  T{ 0}    (equivalent / equal)
    //   else              ->  T{ 1}    (greater)
    // Operands are captured once via the recursive convert_ast on the
    // children — preserving the IR-level cmp_three_way2t up to here.
    const cmp_three_way2t &cw = to_cmp_three_way2t(expr);

    expr2tc lt = lessthan2tc(cw.side_1, cw.side_2);
    expr2tc eq = equality2tc(cw.side_1, cw.side_2);
    expr2tc inner = if2tc(
      cw.type, eq, make_cmp_value(cw.type, 0), make_cmp_value(cw.type, 1));
    expr2tc outer = if2tc(cw.type, lt, make_cmp_value(cw.type, -1), inner);

    // Floating-point operands yield std::partial_ordering, whose fourth
    // result is `unordered` when either operand is NaN ([expr.spaceship]/4).
    // Without this the NaN case falls through the chain above and is reported
    // as `greater`. The sentinel must agree with std::partial_ordering's
    // representation in src/cpp/library/compare, which follows libc++.
    if (is_floatbv_type(cw.side_1) || is_floatbv_type(cw.side_2))
    {
      constexpr int partial_ordering_unordered = -127;
      expr2tc gt = greaterthan2tc(cw.side_1, cw.side_2);
      expr2tc ordered = or2tc(lt, or2tc(eq, gt));
      outer = if2tc(
        cw.type,
        ordered,
        outer,
        make_cmp_value(cw.type, partial_ordering_unordered));
    }

    a = convert_ast(outer);
    break;
  }
  case expr2t::lessthan_id:
  {
    const lessthan2t &lt = to_lessthan2t(expr);
    // Pointer relation:
    if (is_pointer_type(lt.side_1))
    {
      a = convert_ptr_cmp(lt.side_1, lt.side_2, expr);
    }
    else if (int_encoding)
    {
      a = mk_lt(args[0], args[1]);
      if (ir_ieee && is_floatbv_type(lt.side_1) && is_floatbv_type(lt.side_2))
        a = ir_ieee_api->apply_nan_cmp(a, args[0], args[1], false);
    }
    else if (is_floatbv_type(lt.side_1) && is_floatbv_type(lt.side_2))
    {
      a = fp_api->mk_smt_fpbv_lt(args[0], args[1]);
    }
    else if (is_fixedbv_type(lt.side_1) && is_fixedbv_type(lt.side_2))
    {
      a = mk_bvslt(args[0], args[1]);
    }
    else if (is_unsignedbv_type(lt.side_1) && is_unsignedbv_type(lt.side_2))
    {
      a = mk_bvult(args[0], args[1]);
    }
    else
    {
      assert(is_signedbv_type(lt.side_1) && is_signedbv_type(lt.side_2));
      a = mk_bvslt(args[0], args[1]);
    }
    break;
  }
  case expr2t::lessthanequal_id:
  {
    const lessthanequal2t &lte = to_lessthanequal2t(expr);
    // Pointer relation:
    if (is_pointer_type(lte.side_1))
    {
      a = convert_ptr_cmp(lte.side_1, lte.side_2, expr);
    }
    else if (int_encoding)
    {
      a = mk_le(args[0], args[1]);
      if (ir_ieee && is_floatbv_type(lte.side_1) && is_floatbv_type(lte.side_2))
        a = ir_ieee_api->apply_nan_cmp(a, args[0], args[1], false);
    }
    else if (is_floatbv_type(lte.side_1) && is_floatbv_type(lte.side_2))
    {
      a = fp_api->mk_smt_fpbv_lte(args[0], args[1]);
    }
    else if (is_fixedbv_type(lte.side_1) && is_fixedbv_type(lte.side_2))
    {
      a = mk_bvsle(args[0], args[1]);
    }
    else if (is_unsignedbv_type(lte.side_1) && is_unsignedbv_type(lte.side_2))
    {
      a = mk_bvule(args[0], args[1]);
    }
    else
    {
      assert(is_signedbv_type(lte.side_1) && is_signedbv_type(lte.side_2));
      a = mk_bvsle(args[0], args[1]);
    }
    break;
  }
  case expr2t::greaterthan_id:
  {
    const greaterthan2t &gt = to_greaterthan2t(expr);
    // Pointer relation:
    if (is_pointer_type(gt.side_1))
    {
      a = convert_ptr_cmp(gt.side_1, gt.side_2, expr);
    }
    else if (int_encoding)
    {
      a = mk_gt(args[0], args[1]);
      if (ir_ieee && is_floatbv_type(gt.side_1) && is_floatbv_type(gt.side_2))
        a = ir_ieee_api->apply_nan_cmp(a, args[0], args[1], false);
    }
    else if (is_floatbv_type(gt.side_1) && is_floatbv_type(gt.side_2))
    {
      a = fp_api->mk_smt_fpbv_gt(args[0], args[1]);
    }
    else if (is_fixedbv_type(gt.side_1) && is_fixedbv_type(gt.side_2))
    {
      a = mk_bvsgt(args[0], args[1]);
    }
    else if (is_unsignedbv_type(gt.side_1) && is_unsignedbv_type(gt.side_2))
    {
      a = mk_bvugt(args[0], args[1]);
    }
    else
    {
      assert(is_signedbv_type(gt.side_1) && is_signedbv_type(gt.side_2));
      a = mk_bvsgt(args[0], args[1]);
    }
    break;
  }
  case expr2t::greaterthanequal_id:
  {
    const greaterthanequal2t &gte = to_greaterthanequal2t(expr);
    // Pointer relation:
    if (is_pointer_type(gte.side_1))
    {
      a = convert_ptr_cmp(gte.side_1, gte.side_2, expr);
    }
    else if (int_encoding)
    {
      a = mk_ge(args[0], args[1]);
      if (ir_ieee && is_floatbv_type(gte.side_1) && is_floatbv_type(gte.side_2))
        a = ir_ieee_api->apply_nan_cmp(a, args[0], args[1], false);
    }
    else if (is_floatbv_type(gte.side_1) && is_floatbv_type(gte.side_2))
    {
      a = fp_api->mk_smt_fpbv_gte(args[0], args[1]);
    }
    else if (is_fixedbv_type(gte.side_1) && is_fixedbv_type(gte.side_2))
    {
      a = mk_bvsge(args[0], args[1]);
    }
    else if (is_unsignedbv_type(gte.side_1) && is_unsignedbv_type(gte.side_2))
    {
      a = mk_bvuge(args[0], args[1]);
    }
    else
    {
      assert(is_signedbv_type(gte.side_1) && is_signedbv_type(gte.side_2));
      a = mk_bvsge(args[0], args[1]);
    }
    break;
  }
  case expr2t::concat_id:
  {
    if (int_encoding)
      return convert_concat_int_mode(args[0], args[1], expr);
    else
      a = mk_concat(args[0], args[1]);
    break;
  }
  case expr2t::implies_id:
  {
    a = mk_implies(args[0], args[1]);
    break;
  }
  /* According to the SMT-lib, LIRA focuses on arithmetic operations
     involving integers and reals. Still, it does not inherently handle
     bitwise operations, as these fall under the domain of bit-vector theories.
     Here, we combine LIRA and bitwise operations (such as &, |, ^)
     in a way that aligns with arithmetic constraints.
  */
  case expr2t::bitand_id:
  case expr2t::bitor_id:
  case expr2t::bitxor_id:
  {
    a = convert_bitop(expr, args);
    break;
  }
  case expr2t::bitnot_id:
  {
    a = convert_bitnot(args[0]);
    break;
  }
  case expr2t::not_id:
  {
    assert(is_bool_type(expr));
    a = mk_not(args[0]);
    break;
  }
  case expr2t::neg_id:
  {
    const neg2t &neg = to_neg2t(expr);
    if (int_encoding)
    {
      a = mk_neg(args[0]);
      if (ir_ieee && is_floatbv_type(neg.value))
      {
        ir_ieee_api->propagate_nan_pred(a, args[0]);
        ir_ieee_api->store_zero_sign(a, args[0], true);
      }
    }
    else if (is_floatbv_type(neg.value))
    {
      a = fp_api->mk_smt_fpbv_neg(args[0]);
    }
    else
    {
      a = mk_bvneg(args[0]);
    }
    break;
  }
  case expr2t::and_id:
  {
    a = mk_and(args[0], args[1]);
    break;
  }
  case expr2t::or_id:
  {
    a = mk_or(args[0], args[1]);
    break;
  }
  case expr2t::xor_id:
  {
    a = mk_xor(args[0], args[1]);
    break;
  }
  case expr2t::bitcast_id:
  {
    a = convert_bitcast(expr);
    break;
  }
  case expr2t::extract_id:
  {
    a = convert_extract(to_extract2t(expr));
    break;
  }
  case expr2t::code_comma_id:
  {
    /*
      TODO: for some reason comma expressions survive when they are under
      * RETURN statements. They should have been taken care of at the GOTO
      * level. Remove this code once we do!

      the expression on the right side will become the value of the entire
      comma-separated expression.

      e.g.
        return side_1, side_2;
      equals to
        side1;
        return side_2;
    */
    const code_comma2t &cm = to_code_comma2t(expr);
    a = convert_ast(cm.side_2);
    break;
  }
  case expr2t::forall_id:
  case expr2t::exists_id:
  {
    // TODO: technically the forall could be a list of symbols
    // TODO: how to support other assertions inside it? e.g., buffer-overflow,
    // arithmetic-overflow, etc...
    expr2tc symbol;
    expr2tc predicate;

    if (is_forall2t(expr))
    {
      symbol = to_forall2t(expr).side_1;
      predicate = to_forall2t(expr).side_2;
    }
    else
    {
      symbol = to_exists2t(expr).side_1;
      predicate = to_exists2t(expr).side_2;
    }

    // We only want expressions of typecast(address_of(symbol)) or
    // address_of(symbol).
    {
      if (
        const typecast2t *tc = try_to_typecast2t(symbol);
        tc && is_address_of2t(tc->from))
        symbol = to_address_of2t(tc->from).ptr_obj;

      else if (is_address_of2t(symbol))
        symbol = to_address_of2t(symbol).ptr_obj;

      if (!is_symbol2t(symbol))
      {
        log_error(
          "Could not resolve expression into unique symbol. Please open an "
          "issue.");
        symbol->dump();
        abort();
      }
    }

    // Create a fresh symbol to use as the bound variable.  Using the
    // original SSA symbol would be wrong whenever it already has a
    // concrete value in the smt_cache (e.g. a loop counter reused as a
    // quantifier variable); a fresh name is always unassigned.
    std::vector<expr2tc> bound_leaves;
    expr2tc bound_symbol;
    if (is_struct_type(symbol->type) && owned_tuple_api)
      bound_symbol =
        make_bound_struct(symbol->type, quantifier_counter, bound_leaves);
    else
    {
      bound_symbol = symbol2tc(
        symbol->type,
        fmt::format("__ESBMC_quantifier_{}", quantifier_counter++));
      bound_leaves.push_back(bound_symbol);
    }

    // Inline any nested forall/exists definition so that
    // replace_name_in_body can substitute `bound_symbol` for the outer
    // variable throughout the entire (possibly nested) predicate.  Without
    // this step the original SSA symbol would remain free inside the
    // cached inner-forall formula and the outer quantifier would be vacuous.
    expr2tc expanded = predicate->clone();
    expand_quantifier_defs_in(expanded, forall_defs_);

    replace_name_in_body(symbol, bound_symbol, expanded);
    if (!is_symbol2t(bound_symbol))
      if (expr2tc simplified = expanded->simplify(); !is_nil_expr(simplified))
        expanded = simplified;

    std::vector<smt_astt> bound_asts;
    bound_asts.reserve(bound_leaves.size());
    for (const expr2tc &leaf : bound_leaves)
      bound_asts.push_back(convert_ast(leaf));
    a = mk_quantifier(is_forall2t(expr), bound_asts, convert_ast(expanded));
    break;
  }
  case expr2t::array_lambda_id:
    a = convert_array_lambda(expr);
    break;
  case expr2t::uninterpreted_func_id:
  {
    const uninterpreted_func2t &uf = to_uninterpreted_func2t(expr);
    // 'args' already holds the converted arguments (the default operand loop
    // above). The solver declares one function symbol per name and applies it
    // here, so functional congruence is enforced natively.
    a = mk_smt_uninterpreted_function(
      uf.function_name.as_string(), args, convert_sort(uf.type));
    break;
  }
  default:
    log_error("Couldn't convert expression in unrecognised format\n{}", *expr);
    abort();
  }

  a = ir_ieee_api->carry_nan_in_value(expr, a);
  a = ir_ieee_api->wrap_narrow_int(expr, a);
  smt_cache.insert({expr, a, ctx_level});
  return a;
}

/// Encode a remainder: compositional as a - (a / b) * b when the
/// formula also divides the same operands, the rem primitive otherwise.
smt_astt
smt_solver_baset::convert_modulus(const modulus2t &m, smt_astt a, smt_astt b)
{
  if (int_encoding)
    return mk_truncated_rem(m.type, a, b);
  if (is_fixedbv_type(m.side_1) && is_fixedbv_type(m.side_2))
    return mk_bvsmod(a, b);

  assert(is_bv_type(m.side_1) && is_bv_type(m.side_2));
  const bool both_unsigned =
    is_unsignedbv_type(m.side_1) && is_unsignedbv_type(m.side_2);
  if (const unsigned k = both_unsigned ? 0 : sdiv_pow2_exponent(m.side_2, a, b))
  {
    const BigInt mask =
      BigInt::power2(a->sort->get_data_width()) - BigInt::power2(k);
    return mk_bvsub(
      a, mk_bvand(sdiv_pow2_biased(*this, a, k), mk_smt_bv(mask, a->sort)));
  }
  if (divided_operand_pairs.contains({m.side_1, m.side_2}))
  {
    smt_astt quot = both_unsigned ? mk_bvudiv(a, b) : mk_bvsdiv(a, b);
    return mk_bvsub(a, mk_bvmul(quot, b));
  }
  return both_unsigned ? mk_bvumod(a, b) : mk_bvsmod(a, b);
}

/// SMT-LIB integer div/mod are Euclidean (0 <= mod < |b|); C11 6.5.5p6
/// truncates toward zero. The two agree on a non-negative dividend whatever
/// b's sign, so apply them to |a| and give the result a's sign: one div or
/// mod per operation, as before (#8662). Unsigned operations stay Euclidean:
/// integer-mode byte extraction (smt_byteops.cpp) relies on that.
static smt_astt
with_dividend_sign(smt_solver_baset &s, smt_astt a, smt_astt of_abs_a)
{
  smt_astt a_neg = s.mk_lt(a, s.mk_smt_int(BigInt(0)));
  return s.mk_ite(a_neg, s.mk_neg(of_abs_a), of_abs_a);
}

static smt_astt abs_int(smt_solver_baset &s, smt_astt a)
{
  return s.mk_ite(s.mk_lt(a, s.mk_smt_int(BigInt(0))), s.mk_neg(a), a);
}

smt_astt
smt_solver_baset::mk_truncated_div(const type2tc &type, smt_astt a, smt_astt b)
{
  if (!is_signedbv_type(type) || a->sort->id != SMT_SORT_INT)
    return mk_div(a, b);
  return with_dividend_sign(*this, a, mk_div(abs_int(*this, a), b));
}

smt_astt
smt_solver_baset::mk_truncated_rem(const type2tc &type, smt_astt a, smt_astt b)
{
  if (!is_signedbv_type(type) || a->sort->id != SMT_SORT_INT)
    return mk_mod(a, b);
  return with_dividend_sign(*this, a, mk_mod(abs_int(*this, a), b));
}

smt_astt smt_solver_baset::abstract_nonlinear(const expr2tc &expr)
{
  const bool nonlinear = is_mul2t(expr) || is_div2t(expr) || is_modulus2t(expr);
  if (
    !nonlinear || int_encoding || !is_bv_type(expr) ||
    !options.get_bool_option("abstract-nonlinear"))
    return nullptr;
  std::vector<smt_astt> args;
  for (std::size_t i = 0; i < 2; i++)
  {
    const expr2tc &side = *expr->get_sub_expr(i);
    if (!is_bv_type(side) || is_constant_int2t(strip_typecasts(side)))
      return nullptr;
    args.push_back(convert_ast(side));
  }
  abstracted_division |= !is_mul2t(expr);
  // Signed and unsigned division differ, so each has its own function.
  return mk_smt_uninterpreted_function(
    fmt::format(
      "__ESBMC_{}_{}{}",
      get_expr_id(expr),
      is_signedbv_type(expr) ? "s" : "u",
      expr->type->get_width()),
    args,
    convert_sort(expr->type));
}

void smt_solver_baset::note_division_operands(
  const expr2tc &expr,
  std::unordered_set<const expr2t *> &seen)
{
  if (is_nil_expr(expr))
    return;
  if (!seen.insert(expr.get()).second)
    return;
  if (is_div2t(expr))
  {
    const div2t &d = to_div2t(expr);
    divided_operand_pairs.emplace(d.side_1, d.side_2);
  }
  expr->foreach_operand(
    [this, &seen](const expr2tc &e) { note_division_operands(e, seen); });
}

void smt_solver_baset::assert_expr(const expr2tc &e)
{
  assert_ast(convert_ast(e));
}

void smt_solver_baset::assert_ast(smt_astt a)
{
  if (!is_nil_expr(reading_model))
  {
    log_error(
      "Reading the model value of\n{}\nasserted a constraint, which discards "
      "the model",
      reading_model->pretty());
    abort();
  }
  assert_ast_in_solver(a);
}

smt_sortt smt_solver_baset::convert_sort(const type2tc &type)
{
  smt_sort_cachet::const_iterator it = sort_cache.find(type);
  if (it != sort_cache.end())
  {
    return it->second;
  }

  smt_sortt result = nullptr;
  switch (type->type_id)
  {
  case type2t::bool_id:
    result = boolean_sort;
    break;

  case type2t::complex_id:
  case type2t::struct_id:
    result = tuple_api->mk_struct_sort(type);
    break;

  case type2t::code_id:
  case type2t::pointer_id:
    result = tuple_api->mk_struct_sort(pointer_struct);
    break;

  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
  {
    result = mk_int_bv_sort(type->get_width());
    break;
  }

  case type2t::fixedbv_id:
  {
    unsigned int int_bits = to_fixedbv_type(type).integer_bits;
    unsigned int width = type->get_width();
    result = mk_real_fp_sort(int_bits, width - int_bits);
    break;
  }

  case type2t::floatbv_id:
  {
    unsigned int sw = to_floatbv_type(type).fraction;
    unsigned int ew = to_floatbv_type(type).exponent;
    result = mk_real_fp_sort(ew, sw);
    break;
  }

  case type2t::vector_id:
  case type2t::array_id:
  {
    // Nested infinite arrays (e.g. Solidity nested mappings): do NOT flatten.
    // Create Array(BV64, Array(BV64, V)) with recursive convert_sort.
    // Only applicable to genuine array types — vectors are always finite,
    // and to_array_type(vector_type) throws std::bad_cast under -DNDEBUG-off
    // builds (where the type_macros' dynamic_cast is real, not static_cast).
    if (is_array_type(type))
    {
      const array_type2t &arrtype = to_array_type(type);
      if (arrtype.size_is_infinite && is_array_type(arrtype.subtype))
      {
        type2tc t = make_array_domain_type(arrtype);
        smt_sortt d = mk_int_bv_sort(t->get_width());
        smt_sortt r = convert_sort(arrtype.subtype);
        result = mk_array_sort(d, r);
        break;
      }
    }

    // Index arrays by the smallest integer required to represent its size.
    // Unless it's either infinite or dynamic in size, in which case use the
    // machine int size. Also, faff about if it's an array of arrays, extending
    // the domain.
    type2tc t = make_array_domain_type(to_array_type(flatten_array_type(type)));
    smt_sortt d = mk_int_bv_sort(t->get_width());

    // Determine the range if we have arrays of arrays.
    type2tc range = get_flattened_array_subtype(type);
    if (is_tuple_ast_type(range))
    {
      type2tc thetype = flatten_array_type(type);
      rewrite_ptrs_to_structs(thetype);
      result = tuple_api->mk_struct_sort(thetype);
      break;
    }

    // Work around QF_AUFBV demanding arrays of bitvectors.
    smt_sortt r;
    if (is_bool_type(range) && !array_api->supports_bools_in_arrays)
    {
      r = mk_int_bv_sort(1);
    }
    else
    {
      r = convert_sort(range);
    }
    result = mk_array_sort(d, r);
    break;
  }
  case type2t::union_id:
  {
    result = mk_int_bv_sort(type_byte_size_bits(type).to_uint64());
    break;
  }

  case type2t::empty_id:
    // Empty type can appear during Solidity nested mapping encoding
    // when the 'with' expression generates intermediate void-typed
    // subexpressions. Return a minimal sort as placeholder — these are never
    // directly used in solver queries and the verification result is
    // unaffected.
    result = mk_int_bv_sort(1);
    break;

  default:
    log_error(
      "Unexpected type ID {} reached SMT conversion", get_type_id(type));
    abort();
  }

  sort_cache.insert(smt_sort_cachet::value_type(type, result));
  return result;
}

static std::string fixed_point(const std::string &v, unsigned width)
{
  const int precision = 1000000;
  std::string i;
  std::string f;
  std::string b;
  std::string result;
  double integer;
  double fraction;
  double base;

  i = extract_magnitude(v, width);
  f = extract_fraction(v, width);
  b = integer2string(power(2, width / 2), 10);

  integer = atof(i.c_str());
  fraction = atof(f.c_str());
  base = atof(b.c_str());

  fraction = (fraction / base);

  if (fraction < 0)
    fraction = -fraction;

  fraction = fraction * precision;

  if (fraction == 0)
    result = double2string(integer);
  else
  {
    int64_t numerator = ((integer * precision) + fraction);
    result = itos(numerator) + "/" + double2string(precision);
  }

  return result;
}

smt_astt smt_solver_baset::convert_terminal(const expr2tc &expr)
{
  switch (expr->expr_id)
  {
  case expr2t::constant_int_id:
  {
    const constant_int2t &theint = to_constant_int2t(expr);
    unsigned int width = expr->type->get_width();
    if (int_encoding)
      return mk_smt_int(theint.value);

    return mk_smt_bv(theint.value, width);
  }
  case expr2t::constant_fixedbv_id:
  {
    const constant_fixedbv2t &thereal = to_constant_fixedbv2t(expr);
    if (int_encoding)
    {
      std::string val = thereal.value.to_expr().value().as_string();
      std::string result = fixed_point(val, thereal.value.spec.width);
      return mk_smt_real(result);
    }

    assert(
      thereal.type->get_width() <= 64 &&
      "Converting fixedbv constant to"
      " SMT, too large to fit into a uint64_t");

    uint64_t magnitude;
    uint64_t fraction;
    uint64_t fin;
    unsigned int bitwidth = thereal.type->get_width();
    std::string m;
    std::string f;
    std::string c;
    std::string theval = thereal.value.to_expr().value().as_string();

    m = extract_magnitude(theval, bitwidth);
    f = extract_fraction(theval, bitwidth);
    magnitude = strtoll(m.c_str(), nullptr, 10);
    fraction = strtoll(f.c_str(), nullptr, 10);

    magnitude <<= (bitwidth / 2);
    fin = magnitude | fraction;

    return mk_smt_bv(BigInt(fin), bitwidth);
  }
  case expr2t::constant_floatbv_id:
  {
    const constant_floatbv2t &thereal = to_constant_floatbv2t(expr);
    if (int_encoding)
    {
      if (thereal.value.is_zero())
      {
        // A literal -0.0 constant is a second source of IEEE 754 negative
        // zero, alongside the subnormal-flush case handled by
        // mk_subnormal_flush. Reuse the same neg_zero_pred side-channel
        // rather than adding new tracking machinery -- but tag a fresh
        // symbol constrained equal to zero, not the shared mk_smt_real("0")
        // AST directly: nothing guarantees mk_smt_real returns a distinct
        // pointer per call (see its declaration), so tagging the literal
        // itself could let an ordinary +0.0 silently inherit this
        // predicate if any backend ever memoises real constants by value.
        // Mirrors the NaN branch below, which mints mk_fresh(...) for the
        // same reason.
        int_mode_note_fp_constant(mk_smt_real("0"), thereal.value);
        if (ir_ieee && thereal.value.get_sign())
        {
          smt_astt neg_zero_ast =
            mk_fresh(mk_real_sort(), "ir_ieee::neg_zero_const::", nullptr);
          smt_astt is_zero = mk_eq(neg_zero_ast, mk_smt_real("0"));
          assert_ast(is_zero);
          ir_ieee_api->store_neg_zero_pred(neg_zero_ast, is_zero);
          return neg_zero_ast;
        }
        return mk_smt_real("0");
      }
      if (thereal.value.is_NaN())
      {
        if (ir_ieee)
        {
          smt_astt nan_var =
            mk_fresh(mk_real_sort(), "ir_ieee::nan_const::", nullptr);
          ir_ieee_api->store_nan_pred(nan_var, mk_smt_bool(true));
          return nan_var;
        }
        return mk_smt_real("0");
      }
      if (thereal.value.is_infinity())
      {
        // Encode ±∞ as ±double_inf_sentinel (one above double max_normal) for
        // all float widths. Using the double sentinel universally ensures that
        // a float INFINITY constant typecast to double (C's INFINITY macro is
        // float) produces the same value as a double IEEE_DIV(x,0) result.
        // The double sentinel exceeds both single and double max_normal, so
        // isinf/isfinite predicates work correctly for both precisions.
        // NaN is handled above; infinity is encoded as a sentinel value here.
        smt_astt sentinel = get_double_inf_sentinel();
        if (thereal.value.get_sign())
          return mk_sub(get_zero_real(), sentinel);
        return sentinel;
      }
      BigInt frac;
      BigInt exp;
      thereal.value.extract_base2(frac, exp);
      std::string result;
      if (exp >= 0)
        result = integer2string(frac * power(2, exp));
      else
        result = integer2string(frac) + "/" + integer2string(power(2, -exp));
      if (thereal.value.get_sign())
        result = "-" + result;
      smt_astt finite = mk_smt_real(result);
      int_mode_note_fp_constant(finite, thereal.value);
      return finite;
    }

    unsigned int fraction_width = to_floatbv_type(thereal.type).fraction;
    unsigned int exponent_width = to_floatbv_type(thereal.type).exponent;
    if (thereal.value.is_NaN())
      return fp_api->mk_smt_fpbv_nan(
        thereal.value.get_sign(), exponent_width, fraction_width + 1);

    bool sign = thereal.value.get_sign();
    if (thereal.value.is_infinity())
      return fp_api->mk_smt_fpbv_inf(sign, exponent_width, fraction_width + 1);

    return fp_api->mk_smt_fpbv(thereal.value);
  }
  case expr2t::constant_bool_id:
  {
    const constant_bool2t &thebool = to_constant_bool2t(expr);
    return mk_smt_bool(thebool.value);
  }
  case expr2t::symbol_id:
  {
    const symbol2t &sym = to_symbol2t(expr);

    /* The `__ESBMC_alloc` symbol is required for finalize_pointer_chain() to
     * work, see #775. We should actually ensure here, that this is the version
     * of the symbol active when smt_memspace allocates the new object.
     *
     * XXXfbrausse: How can we ensure this? */
    if (sym.thename == "c:@__ESBMC_alloc")
      current_valid_objects_sym = expr;

    // Special case for tuple symbols
    if (is_tuple_ast_type(expr))
      return tuple_api->mk_tuple_symbol(
        sym.get_symbol_name(), convert_sort(sym.type));

    if (is_array_type(expr))
    {
      // Determine the range if we have arrays of arrays.
      type2tc range = get_flattened_array_subtype(expr->type);

      // If this is an array of structs, we have a tuple array sym.
      if (is_tuple_ast_type(range))
        return tuple_api->mk_tuple_array_symbol(expr);
    }

    // Just a normal symbol. Possibly an array symbol.
    std::string name = sym.get_symbol_name();
    smt_sortt sort = convert_sort(sym.type);

    if (is_array_type(expr))
    {
      smt_sortt subtype = convert_sort(get_flattened_array_subtype(sym.type));
      smt_astt arr_ast = array_api->mk_array_symbol(name, sort, subtype);
      assert_nondet_array_range(arr_ast, name, sym.type);
      return arr_ast;
    }

    smt_astt sym_ast = mk_smt_symbol(name, sort);

    ir_ieee_api->assert_symbol_range(name, sym_ast, sym);

    if (int_encoding && name.starts_with("nondet$symex::nondet"))
    {
      assert_nondet_float_representable(sym_ast, sym.type);
      assert_nondet_unsigned_range(sym_ast, sym.type);
    }

    return sym_ast;
  }

  default:
    log_error("Converting unrecognized terminal expr to SMT\n{}", *expr);
    abort();
  }
}

void smt_solver_baset::assert_nondet_float_representable(
  smt_astt sym_ast,
  const type2tc &type)
{
  if (!is_floatbv_type(type))
    return;

  // A nondet float is otherwise an unconstrained real. Without this,
  // it can take a value strictly between 0 and the smallest subnormal
  // (a magnitude no floating-point operation ever produces), which
  // breaks identities like x+0==x and f+g>=f for g>0 now that
  // arithmetic results in that gap are flushed to zero (#2578).
  // Representability doesn't depend on a rounding mode, so pass a nil
  // expr2tc: mk_subnormal_flush falls back to its magnitude-only
  // threshold, which is the correct (not merely conservative) check here.
  const floatbv_type2t &fbv_type = to_floatbv_type(type);
  assert_ast(mk_eq(sym_ast, mk_subnormal_flush(sym_ast, fbv_type, expr2tc())));

  if (!ir_ieee)
    return;

  smt_astt nan_pred =
    mk_fresh(mk_bool_sort(), "ir_ieee::nondet_nan::", nullptr);
  ir_ieee_api->store_nan_pred(sym_ast, nan_pred);

  // A nondet zero may be -0.0 (#11809).
  smt_astt neg_zero_pred =
    mk_fresh(mk_bool_sort(), "ir_ieee::nondet_neg_zero::", nullptr);
  assert_ast(mk_implies(neg_zero_pred, mk_eq(sym_ast, get_zero_real())));
  ir_ieee_api->store_neg_zero_pred(sym_ast, neg_zero_pred);

  // The other half of representability: a magnitude strictly between
  // max_normal and the infinity sentinel is a value no operation can
  // produce, and the two readings of "infinite" disagree there --
  // encode_ieee_mul's invalid-operation term tests |x| > max_normal
  // while a math.h isinf() that compares against INFINITY tests
  // |x| == sentinel. Left unconstrained, 0*f was reported non-zero.
  ir_ieee_api->assert_representable_magnitude(sym_ast, fbv_type);
}

void smt_solver_baset::assert_nondet_array_range(
  smt_astt arr_ast,
  const std::string &name,
  const type2tc &type)
{
  const array_type2t &at = to_array_type(type);
  if (
    !int_encoding || !name.starts_with("nondet$symex::nondet") ||
    at.size_is_infinite || !is_constant_int2t(at.array_size) ||
    (!is_signedbv_type(at.subtype) && !is_unsignedbv_type(at.subtype)) ||
    at.subtype->get_width() >= 32)
    return;

  // An element of a nondet array is an unbounded integer under --ir, so a
  // char could hold 256, which a cast to unsigned char then wraps to 0.
  // Bound the elements that are small enough to enumerate.
  const BigInt size = to_constant_int2t(at.array_size).value;
  if (size > 1024)
    return;

  const unsigned w = at.subtype->get_width();
  const bool is_signed = is_signedbv_type(at.subtype);
  smt_astt lo = mk_smt_int(is_signed ? -BigInt::power2(w - 1) : BigInt(0));
  smt_astt hi =
    mk_smt_int(is_signed ? BigInt::power2(w - 1) - 1 : BigInt::power2(w) - 1);
  for (BigInt i = 0; i < size; ++i)
  {
    smt_astt elem = arr_ast->select(this, constant_int2tc(get_int64_type(), i));
    assert_ast(mk_le(lo, elem));
    assert_ast(mk_le(elem, hi));
  }
}

void smt_solver_baset::assert_nondet_unsigned_range(
  smt_astt sym_ast,
  const type2tc &type)
{
  if (!is_unsignedbv_type(type))
    return;

  // Under integer encoding an unsigned symbol is an unbounded integer (#12007).
  assert_ast(mk_ge(sym_ast, mk_smt_int(BigInt(0))));
  assert_ast(mk_lt(sym_ast, mk_smt_int(BigInt::power2(type->get_width()))));
}

std::string smt_solver_baset::mk_fresh_name(const std::string &tag)
{
  std::string new_name = "smt_conv::" + tag;
  std::stringstream ss;
  ss << new_name << fresh_map[new_name]++;
  return ss.str();
}

smt_astt smt_solver_baset::mk_fresh(
  smt_sortt s,
  const std::string &tag,
  smt_sortt array_subtype)
{
  std::string newname = mk_fresh_name(tag);

  if (s->id == SMT_SORT_STRUCT)
    return tuple_api->mk_tuple_symbol(newname, s);

  if (s->id == SMT_SORT_ARRAY)
  {
    assert(
      array_subtype != nullptr &&
      "Must call mk_fresh for arrays with a subtype");
    return array_api->mk_array_symbol(newname, s, array_subtype);
  }

  return mk_smt_symbol(newname, s);
}

smt_astt smt_solver_baset::convert_popcount(const expr2tc &expr)
{
  expr2tc op = to_popcount2t(expr).operand;

  // repeatedly compute x = (x & bitmask) + ((x >> shift) & bitmask)
  auto const width = op->type->get_width();
  for (std::size_t shift = 1; shift < width; shift <<= 1)
  {
    // x >> shift
    expr2tc shifted_x = lshr2tc(op->type, op, from_integer(shift, op->type));

    // bitmask is a string of alternating shift-many bits starting from lsb set
    // to 1
    std::string bitstring;
    bitstring.reserve(width);
    for (std::size_t i = 0; i < width / (2 * shift); ++i)
      bitstring += std::string(shift, '0') + std::string(shift, '1');
    expr2tc bitmask =
      constant_int2tc(op->type, binary2integer(bitstring, false));

    // build the expression
    op = add2tc(
      op->type,
      bitand2tc(op->type, op, bitmask),
      bitand2tc(op->type, shifted_x, bitmask));
  }
  // the result is restricted to the result type
  op = typecast2tc(expr->type, op);

  // Try to simplify the expression before encoding it
  simplify(op);

  return convert_ast(op);
}

smt_astt smt_solver_baset::convert_bswap(const expr2tc &expr)
{
  expr2tc op = to_bswap2t(expr).value;

  const std::size_t bits_per_byte = 8;
  const std::size_t width = expr->type->get_width();

  const std::size_t bytes = width / bits_per_byte;
  if (bytes <= 1)
    return convert_ast(op);

  std::vector<expr2tc> thebytes;
  thebytes.reserve(bytes);
  for (std::size_t byte = 0; byte < bytes; byte++)
  {
    thebytes.emplace_back(extract2tc(
      get_uint8_type(),
      op,
      ((byte * bits_per_byte) + (bits_per_byte - 1)),
      (byte * bits_per_byte)));
  }

  expr2tc swap = thebytes[0];
  for (std::size_t i = 1; i < thebytes.size(); i++)
    swap = concat2tc(get_uint_type((i + 1) * 8), swap, thebytes[i]);

  return convert_ast(swap);
}

/* The constant of multi-dimensional @p type whose elements, in row-major
 * order, are @p elems from @p next on; array_create() lays it out. */
static expr2tc nest_row_major(
  const type2tc &type,
  const std::vector<expr2tc> &elems,
  std::size_t &next)
{
  const array_type2t &arr = to_array_type(type);
  const uint64_t n = to_constant_int2t(arr.array_size).value.to_uint64();
  std::vector<expr2tc> members;
  members.reserve(n);
  for (uint64_t i = 0; i < n; i++)
    members.push_back(
      is_array_type(arr.subtype) ? nest_row_major(arr.subtype, elems, next)
                                 : elems[next++]);
  return constant_array2tc(type, members);
}

smt_astt smt_solver_baset::convert_member(const expr2tc &expr)
{
  const member2t &member = to_member2t(expr);

  // Special case unions: bitcast it to bv then convert it back to the
  // requested member type
  if (is_union_type(member.source_value))
  {
    BigInt size = type_byte_size_bits(member.source_value->type);
    expr2tc to_bv =
      bitcast2tc(get_uint_type(size.to_uint64()), member.source_value);
    type2tc type = expr->type;

    // For array members, use byte_extract so that endianness is respected.
    // concat2tc(T, A, B) places A in the high bits; stitch accordingly.
    if (is_array_type(type))
    {
      const bool big_endian =
        (config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN);
      const type2tc elem_type = get_flattened_array_subtype(type);
      const unsigned int elem_bits = elem_type->get_width();
      const unsigned int elem_bytes = elem_bits / 8;
      const unsigned int num_elems = size.to_uint64() / elem_bits;
      const type2tc bytetype = get_uint8_type();

      std::vector<expr2tc> elems;
      elems.reserve(num_elems);
      for (unsigned int i = 0; i < num_elems; i++)
      {
        // Collect elem_bytes bytes for this element.
        std::vector<expr2tc> raw_bytes;
        raw_bytes.reserve(elem_bytes);
        for (unsigned int j = 0; j < elem_bytes; j++)
          raw_bytes.push_back(byte_extract2tc(
            bytetype, to_bv, gen_ulong((i * elem_bytes) + j), big_endian));

        // Stitch bytes into one value.  big-endian: byte 0 at MSB (forward
        // accumulation); little-endian: byte 0 at LSB (reverse accumulation).
        expr2tc val;
        if (big_endian)
        {
          val = raw_bytes[0];
          for (unsigned int j = 1; j < elem_bytes; j++)
            val = concat2tc(
              get_uint_type(val->type->get_width() + 8), val, raw_bytes[j]);
        }
        else
        {
          val = raw_bytes[elem_bytes - 1];
          for (int j = (int)elem_bytes - 2; j >= 0; j--)
            val = concat2tc(
              get_uint_type(val->type->get_width() + 8), val, raw_bytes[j]);
        }
        elems.push_back(bitcast2tc(elem_type, val));
      }
      std::size_t next = 0;
      return convert_ast(nest_row_major(type, elems, next));
    }

    return convert_ast(bitcast2tc(
      type, union_member_bits(to_bv, type_byte_size_bits(type).to_uint64())));
  }

  assert(
    is_struct_type(member.source_value) ||
    is_complex_type(member.source_value) ||
    is_pointer_type(member.source_value));
  unsigned int idx =
    get_member_name_field(member.source_value->type, member.member);

  smt_astt src = convert_ast(member.source_value);
  return src->project(this, idx);
}

smt_astt smt_solver_baset::round_real_to_int(smt_astt a)
{
  // SMT truncates downwards; however C truncates towards zero, which is not
  // the same. (Technically, it's also platform dependant). To get around this,
  // add one to the result in all circumstances, except where the value was
  // already an integer.
  smt_astt is_lt_zero = mk_lt(a, mk_smt_real("0"));

  // The actual conversion
  smt_astt as_int = mk_real2int(a);

  smt_astt one = mk_smt_int(BigInt(1));
  smt_astt plus_one = mk_add(one, as_int);

  // If it's an integer, just keep it's untruncated value.
  smt_astt is_int = mk_isint(a);
  smt_astt selected = mk_ite(is_int, as_int, plus_one);

  // Switch on whether it's > or < 0.
  return mk_ite(is_lt_zero, selected, as_int);
}

smt_astt smt_solver_baset::rounding_mode_is(
  const expr2tc &rounding_mode,
  ieee_floatt::rounding_modet m)
{
  if (is_nil_expr(rounding_mode))
    return mk_smt_bool(false);
  if (is_constant_int2t(rounding_mode))
    return mk_smt_bool(to_constant_int2t(rounding_mode).value == BigInt(m));
  return mk_eq(convert_ast(rounding_mode), mk_smt_int(BigInt(m)));
}

smt_astt smt_solver_baset::round_int_to_fp(
  smt_astt int_val,
  const floatbv_type2t &fbv_type,
  unsigned int source_width,
  const expr2tc &rounding_mode)
{
  // Binade [2^(S-1+k), 2^(S+k)) has ulp 2^k, S the significand width. A
  // source wider than S is rounded exactly within its width and enclosed
  // within one ulp beyond it, where an int-encoded value (Python's int) goes.
  const unsigned int S = fbv_type.fraction + 1;
  const BigInt bias = power(BigInt(2), BigInt(fbv_type.exponent - 1)) - 1;
  const unsigned int top_k = (bias - fbv_type.fraction).to_uint64();
  const unsigned int max_k = std::min(source_width - S, top_k);

  if (source_width <= S)
    return mk_int2real(int_val);

  smt_astt zero_i = mk_smt_int(BigInt(0));
  smt_astt is_neg = mk_lt(int_val, zero_i);
  smt_astt abs_val = mk_ite(is_neg, mk_neg(int_val), int_val);

  // A symbolic mode (fesetround on some paths) selects among all five.
  auto mode_is = [&](ieee_floatt::rounding_modet m) {
    return rounding_mode_is(rounding_mode, m);
  };
  smt_astt nearest = mk_or(
    mode_is(ieee_floatt::ROUND_TO_EVEN), mode_is(ieee_floatt::ROUND_TO_AWAY));
  smt_astt rna = mode_is(ieee_floatt::ROUND_TO_AWAY);
  // Whether a directed mode rounds the magnitude up, away from zero.
  smt_astt directed_away = mk_or(
    mk_and(mode_is(ieee_floatt::ROUND_TO_PLUS_INF), mk_not(is_neg)),
    mk_and(mode_is(ieee_floatt::ROUND_TO_MINUS_INF), is_neg));

  // abs = q * ulp + rem; one implication per binade keeps every term linear.
  smt_sortt int_sort = mk_int_sort();
  smt_astt q = mk_fresh(int_sort, "ir_ieee::i2f_q::", nullptr);
  smt_astt rem = mk_fresh(int_sort, "ir_ieee::i2f_rem::", nullptr);
  smt_astt ulp = mk_fresh(int_sort, "ir_ieee::i2f_ulp::", nullptr);
  smt_astt half = mk_fresh(int_sort, "ir_ieee::i2f_half::", nullptr);
  assert_ast(mk_implies(
    mk_lt(abs_val, mk_smt_int(power(BigInt(2), BigInt(S)))),
    mk_and(
      mk_and(mk_eq(q, abs_val), mk_eq(rem, zero_i)),
      mk_and(mk_eq(ulp, mk_smt_int(BigInt(1))), mk_eq(half, zero_i)))));
  for (unsigned int k = 1; k <= max_k; k++)
  {
    const BigInt lo = power(BigInt(2), BigInt(S - 1 + k));
    const BigInt step = power(BigInt(2), BigInt(k));
    smt_astt in_binade = mk_le(mk_smt_int(lo), abs_val);
    if (k < top_k)
      in_binade = mk_and(in_binade, mk_lt(abs_val, mk_smt_int(lo * 2)));
    smt_astt step_expr = mk_smt_int(step);
    assert_ast(mk_implies(
      in_binade,
      mk_and(
        mk_and(
          mk_eq(abs_val, mk_add(mk_mul(q, step_expr), rem)),
          mk_and(mk_le(zero_i, rem), mk_lt(rem, step_expr))),
        mk_and(
          mk_eq(ulp, step_expr),
          mk_eq(half, mk_smt_int(power(BigInt(2), BigInt(k - 1))))))));
  }

  smt_astt floor_val = mk_sub(abs_val, rem);
  smt_astt floor_odd =
    mk_eq(mk_mod(q, mk_smt_int(BigInt(2))), mk_smt_int(BigInt(1)));
  smt_astt nearest_up =
    mk_or(mk_gt(rem, half), mk_and(mk_eq(rem, half), mk_or(rna, floor_odd)));
  smt_astt up = mk_and(
    mk_not(mk_eq(rem, zero_i)), mk_ite(nearest, nearest_up, directed_away));
  smt_astt exact_abs = mk_ite(up, mk_add(floor_val, ulp), floor_val);

  // Overflow, IEEE 754-2019 7.4: the nearest modes round to infinity from
  // max_normal + ulp/2 on, a directed mode only away from zero; toward zero
  // the magnitude stops at max_normal. Every result is an integer, so it is
  // built in Int: the int-encoded narrowings stay cheap on an int2real.
  const BigInt max_normal =
    power(BigInt(2), bias + 1) - power(BigInt(2), bias - fbv_type.fraction);
  smt_astt max_i = mk_smt_int(max_normal);
  // get_double_inf_sentinel(), the infinity of every float width.
  smt_astt inf_i = mk_smt_int(
    (power(BigInt(2), BigInt(53)) - 1) * power(BigInt(2), BigInt(971)) + 1);
  smt_astt overflowed = mk_ite(mk_or(nearest, directed_away), inf_i, max_i);
  smt_astt magnitude = exact_abs;
  if (max_k == top_k)
    // The top binade is open, so the exact value itself can overflow.
    magnitude = mk_ite(mk_lt(max_i, exact_abs), overflowed, exact_abs);
  else
  {
    // The exact range ends below 2^bias; past it the value is enclosed by a
    // rounding function per float type and rule, read at |x| so that equal
    // values round alike: nearest within ulp/2 <= |x| / 2^S of |x|, directed
    // within one ulp on its side of |x|.
    smt_astt beyond =
      mk_le(mk_smt_int(power(BigInt(2), BigInt(S + max_k))), abs_val);
    smt_astt half_way =
      mk_smt_int(max_normal + power(BigInt(2), bias - fbv_type.fraction - 1));
    smt_astt scale = mk_smt_int(power(BigInt(2), BigInt(S)));
    smt_astt scaled_abs = mk_mul(abs_val, scale);
    smt_astt two_abs = mk_add(abs_val, abs_val);
    smt_sortt table_sort = mk_array_sort(int_sort, int_sort);
    auto rounded = [&](const std::string &rule) {
      return mk_select(
        mk_smt_symbol(
          "ir_ieee::i2f_" + rule + "_" + std::to_string(fbv_type.exponent) +
            "_" + std::to_string(fbv_type.fraction),
          table_sort),
        abs_val);
    };
    smt_astt even = rounded("even");
    smt_astt away = rounded("away");
    smt_astt mag_up = rounded("up");
    smt_astt mag_down = rounded("down");
    auto within = [&](smt_astt v, smt_astt lo, smt_astt hi) {
      smt_astt scaled = mk_mul(v, scale);
      return mk_and(
        mk_and(mk_le(lo, scaled), mk_le(scaled, hi)), mk_le(v, max_i));
    };
    // Each table is bounded only where its rule does not overflow, which
    // keeps the bound below max_normal satisfiable.
    smt_astt nearest_finite = mk_lt(abs_val, half_way);
    smt_astt directed_finite = mk_le(abs_val, max_i);
    smt_astt near_lo = mk_sub(scaled_abs, abs_val);
    smt_astt near_hi = mk_add(scaled_abs, abs_val);
    assert_ast(mk_implies(
      mk_and(beyond, nearest_finite),
      mk_and(within(even, near_lo, near_hi), within(away, near_lo, near_hi))));
    assert_ast(mk_implies(
      mk_and(beyond, directed_finite),
      mk_and(
        within(mag_up, scaled_abs, mk_add(scaled_abs, two_abs)),
        within(mag_down, mk_sub(scaled_abs, two_abs), scaled_abs))));
    smt_astt enclosed = mk_ite(
      nearest,
      mk_ite(nearest_finite, mk_ite(rna, away, even), overflowed),
      mk_ite(
        directed_finite, mk_ite(directed_away, mag_up, mag_down), overflowed));
    magnitude = mk_ite(beyond, enclosed, exact_abs);
  }
  return mk_int2real(mk_ite(is_neg, mk_neg(magnitude), magnitude));
}

smt_astt smt_solver_baset::round_fixedbv_to_int(
  smt_astt a,
  unsigned int fromwidth,
  unsigned int towidth)
{
  // Perform C rounding: just truncate towards zero. Annoyingly, this isn't
  // that simple for negative numbers, because they're represented as a negative
  // integer _plus_ a positive fraction. So we need to round up if there's a
  // nonzero fraction, and not if there's not.
  unsigned int frac_width = fromwidth / 2;

  // Determine whether the source is signed from its topmost bit.
  smt_astt is_neg_bit = mk_extract(a, fromwidth - 1, fromwidth - 1);
  smt_astt true_bit = mk_smt_bv(BigInt(1), 1);

  // Also collect data for dealing with the magnitude.
  smt_astt magnitude = mk_extract(a, fromwidth - 1, frac_width);
  smt_astt intvalue = mk_sign_ext(magnitude, frac_width);

  // Data for inspecting fraction part
  smt_astt frac_part = mk_extract(a, frac_width - 1, 0);
  smt_astt zero = mk_smt_bv(BigInt(0), frac_width);
  smt_astt is_zero_frac = mk_eq(frac_part, zero);

  // So, we have a base number (the magnitude), and need to decide whether to
  // round up or down. If it's positive, round down towards zero. If it's neg
  // and the fraction is zero, leave it, otherwise round towards zero.

  // We may need a value + 1.
  smt_astt one = mk_smt_bv(BigInt(1), towidth);
  smt_astt intvalue_plus_one = mk_bvadd(intvalue, one);

  smt_astt neg_val = mk_ite(is_zero_frac, intvalue, intvalue_plus_one);

  smt_astt is_neg = mk_eq(true_bit, is_neg_bit);

  // final switch
  return mk_ite(is_neg, neg_val, intvalue);
}

smt_astt smt_solver_baset::make_bool_bit(smt_astt a)
{
  assert(
    a->sort->id == SMT_SORT_BOOL &&
    "Wrong sort fed to "
    "smt_solver_baset::make_bool_bit");
  smt_astt one = int_encoding ? mk_smt_int(BigInt(1)) : mk_smt_bv(BigInt(1), 1);
  smt_astt zero =
    int_encoding ? mk_smt_int(BigInt(0)) : mk_smt_bv(BigInt(0), 1);
  return mk_ite(a, one, zero);
}

smt_astt smt_solver_baset::make_bit_bool(smt_astt a)
{
  assert(
    ((!int_encoding && a->sort->id == SMT_SORT_BV) ||
     (int_encoding && a->sort->id == SMT_SORT_INT)) &&
    "Wrong sort fed to smt_solver_baset::make_bit_bool");

  smt_astt one = int_encoding ? mk_smt_int(BigInt(1)) : mk_smt_bv(BigInt(1), 1);
  return mk_eq(a, one);
}

/** Make an n-ary function application.
 *  Takes a vector of smt_ast's, and creates a single
 *  function app over all the smt_ast's.
 */
template <typename Object, typename Method>
static smt_astt
make_n_ary(const Object o, const Method m, const smt_solver_baset::ast_vec &v)
{
  assert(!v.empty());

  // Chain these.
  smt_astt result = v.front();
  for (std::size_t i = 1; i < v.size(); ++i)
    result = (o->*m)(result, v[i]);

  return result;
}

smt_astt smt_solver_baset::make_n_ary_and(const ast_vec &v)
{
  return v.empty() ? mk_smt_bool(true) // empty conjunction is true
                   : make_n_ary(this, &smt_solver_baset::mk_and, v);
}

smt_astt smt_solver_baset::make_n_ary_or(const ast_vec &v)
{
  return v.empty() ? mk_smt_bool(false) // empty disjunction is false
                   : make_n_ary(this, &smt_solver_baset::mk_or, v);
}

expr2tc
smt_solver_baset::fix_array_idx(const expr2tc &idx, const type2tc &arr_sort)
{
  if (int_encoding)
    return idx;

  smt_sortt s = convert_sort(arr_sort);
  size_t domain_width = s->get_domain_width();

  // Otherwise, we need to extract the lower bits out of this.
  return typecast2tc(
    get_uint_type(domain_width), idx, gen_zero(get_int32_type()));
}

/** Convert the size of an array to its bit width. Essential log2 with
 *  some rounding. */
static unsigned long size_to_bit_width(unsigned long sz)
{
  uint64_t domwidth = 2;
  unsigned int dombits = 1;

  // Shift domwidth up until it is strictly larger than sz, or we risk
  // overflowing. Strictly larger, not just equal: sz itself is the
  // one-past-the-end index, a valid pointer value in C, and a domain that
  // cannot represent it wraps it to 0 and aliases element 0 (#6399).
  while (domwidth != 0x8000000000000000ULL && domwidth <= sz)
  {
    domwidth <<= 1;
    dombits++;
  }

  if (domwidth == 0x8000000000000000ULL)
    dombits = 64;

  return dombits;
}

unsigned long array_domain_width_or_word_size(const array_type2t &arr)
{
  // For constant-size arrays compute the minimal index width; for dynamic/VLA
  // or infinite arrays the size is not known statically, so fall back to the
  // machine word size which is always a valid index width.
  if (!is_nil_expr(arr.array_size) && is_constant_int2t(arr.array_size))
  {
    const BigInt &size = to_constant_int2t(arr.array_size).value;
    if (size.is_uint64())
      return size_to_bit_width(size.to_uint64());
    // A padded flattened size past 2^64: strictly larger, as above
    unsigned long bits = 64;
    while (BigInt::power2(bits) <= size)
      bits++;
    return bits;
  }
  return config.ansi_c.word_size;
}

type2tc make_array_domain_type(const array_type2t &arr)
{
  // Start special casing if this is an array of arrays.
  if (!is_array_type(arr.subtype))
  {
    // Normal array, work out what the domain sort is.
    if (config.options.get_bool_option("int-encoding"))
      return get_uint_type(config.ansi_c.int_width);

    return get_uint_type(array_domain_width_or_word_size(arr));
  }

  // Infinite arrays of arrays (e.g. nested Solidity mappings) are NOT
  // flattened — each level uses its own domain.  flatten_array_type()
  // already skips infinite arrays, so the domain must stay single-level.
  if (arr.size_is_infinite)
    return get_uint_type(array_domain_width_or_word_size(arr));

  // This is a finite array of arrays -- we're going to convert this into a
  // single array that has an extended domain. Work out that width.

  unsigned int domwidth = array_domain_width_or_word_size(arr);

  type2tc subarr = arr.subtype;
  while (is_array_type(subarr))
  {
    domwidth += array_domain_width_or_word_size(to_array_type(subarr));
    subarr = to_array_type(subarr).subtype;
  }

  return get_uint_type(domwidth);
}

expr2tc smt_solver_baset::array_domain_to_width(const type2tc &type)
{
  const unsignedbv_type2t &uint = to_unsignedbv_type(type);
  return constant_int2tc(index_type2(), BigInt::power2(uint.width));
}

static expr2tc gen_additions(const type2tc &type, std::vector<expr2tc> &exprs)
{
  // Reached end of recursion
  if (exprs.size() == 2)
    return add2tc(type, exprs[0], exprs[1]);

  // Remove last two exprs
  expr2tc side1 = exprs.back();
  exprs.pop_back();

  expr2tc side2 = exprs.back();
  exprs.pop_back();

  // Add them together, push back to the vector and recurse
  exprs.push_back(add2tc(type, side1, side2));

  return gen_additions(type, exprs);
}

/* A flattened array gives each constant inner dimension a power-of-two
 * extent, so a flat index is the per-dimension indices side by side and every
 * stride is a shift; a multiplication by any other constant costs the solver
 * a multiplier circuit. A variable dimension keeps its size. */
static BigInt padded_extent(const BigInt &n)
{
  BigInt p = 1;
  while (p < n)
    p *= 2;
  return p;
}

/* @p v as a size_t constant, or a wider one when it does not fit: padding
 * can take a huge array past 2^64 elements, and wrapping would alias rows. */
static expr2tc size_constant(const BigInt &v)
{
  const unsigned width = size_type2()->get_width();
  unsigned bits = width;
  while (v >= BigInt::power2(bits))
    bits++;
  return constant_int2tc(bits == width ? size_type2() : get_uint_type(bits), v);
}

expr2tc row_stride(const type2tc &row)
{
  BigInt constant = 1;
  expr2tc variable;
  for (type2tc t = row; is_array_type(t); t = to_array_type(t).subtype)
  {
    const expr2tc &dim = to_array_type(t).array_size;
    if (is_constant_int2t(dim))
      constant *= padded_extent(to_constant_int2t(dim).value);
    else
    {
      expr2tc d = typecast2tc(size_type2(), dim);
      variable = is_nil_expr(variable) ? d : mul2tc(size_type2(), variable, d);
    }
  }
  if (is_nil_expr(variable))
    return size_constant(constant);

  expr2tc stride =
    mul2tc(size_type2(), variable, constant_int2tc(size_type2(), constant));
  simplify(stride);
  return stride;
}

// A subscript of a subscript selects another flattened dimension, except
// through an infinite array or a vector (get_flattened_array_subtype). A row
// of an infinite array has a term of its own, so its subscripts start afresh.
static bool selects_flattened_dimension(const index2t &index)
{
  const expr2tc &src = index.source_value;
  return is_index2t(src) && !is_vector_type(src->type) &&
         !is_infinite_array_type(src->type) &&
         !is_infinite_array_type(to_index2t(src).source_value->type);
}

expr2tc
smt_solver_baset::decompose_select_chain(const expr2tc &expr, expr2tc &base)
{
  const index2t *idx = &to_index2t(expr);

  // First we need to find the flatten_array_type, to cast symbols/constants
  // with different types during the addition and multiplication. They'll be
  // casted to the flattened array index type
  while (selects_flattened_dimension(*idx))
    idx = &to_index2t(idx->source_value);

  type2tc subtype = make_array_domain_type(
    to_array_type(flatten_array_type(idx->source_value->type)));

  // Rewrite the store chain as additions and multiplications
  idx = &to_index2t(expr);

  // Multiplications will hold of the mult2tc terms, we have to
  // add them together in the end
  std::vector<expr2tc> multiplications;
  multiplications.push_back(typecast2tc(subtype, idx->index));

  while (selects_flattened_dimension(*idx))
  {
    idx = &to_index2t(idx->source_value);
    assert(is_array_type(idx->type));

    multiplications.push_back(mul2tc(
      subtype,
      typecast2tc(subtype, row_stride(idx->type)),
      typecast2tc(subtype, idx->index)));
  }

  if (multiplications.size() == 1)
  {
    // Single-level select into a multi-dimensional type (e.g. reading one row
    // of a 2-D array after a slice). Return the lone index directly.
    base = idx->source_value;
    expr2tc output = multiplications[0];
    simplify(output);
    return output;
  }

  // Add them together
  expr2tc output = gen_additions(subtype, multiplications);

  // Try to simplify the expression
  simplify(output);

  // Give the caller the base array object / thing. So that it can actually
  // select out of the right piece of data.
  base = idx->source_value;
  return output;
}

expr2tc smt_solver_baset::decompose_store_chain(
  const expr2tc &expr,
  expr2tc &update_val)
{
  const with2t *with = &to_with2t(expr);

  // First we need to find the flatten_array_type, to cast symbols/constants
  // with different types during the addition and multiplication. They'll be
  // casted to the flattened array index type
  type2tc subtype = make_array_domain_type(
    to_array_type(flatten_array_type(with->source_value->type)));

  // Multiplications will hold of the mult2tc terms, we have to
  // add them together in the end
  std::vector<expr2tc> multiplications;

  assert(is_array_type(with->update_value));
  multiplications.push_back(mul2tc(
    subtype,
    typecast2tc(subtype, row_stride(with->update_value->type)),
    typecast2tc(subtype, with->update_field)));

  while (is_with2t(with->update_value) && is_array_type(with->update_value))
  {
    with = &to_with2t(with->update_value);

    multiplications.push_back(mul2tc(
      subtype,
      typecast2tc(subtype, row_stride(with->update_value->type)),
      typecast2tc(subtype, with->update_field)));
  }

  if (multiplications.size() == 1)
  {
    // Single-level store into a multi-dimensional type (e.g. updating one row
    // of a 2-D array after a slice). Return the lone index directly.
    update_val = with->update_value;
    expr2tc output = typecast2tc(subtype, to_with2t(expr).update_field);
    simplify(output);
    return output;
  }

  // Add them together
  expr2tc output = gen_additions(subtype, multiplications);

  // Try to simplify the expression
  simplify(output);

  // Fix base expr
  update_val = with->update_value;
  return output;
}

/* The expression an array `with` chain is rooted at. */
static const expr2tc &with_chain_base(const expr2tc &e)
{
  const expr2tc *p = &e;
  while (is_with2t(*p))
    p = &to_with2t(*p).source_value;
  return *p;
}

/* The expression a select chain is rooted at. */
static const expr2tc &select_chain_root(const expr2tc &e)
{
  const expr2tc *p = &e;
  while (is_index2t(*p))
    p = &to_index2t(*p).source_value;
  return *p;
}

/* Whether @p e denotes a *row* of a multi-dimensional array: an array-typed
 * expression the SMT layer has no term for, because flatten_array_type()
 * collapses the enclosing array and a partial index into the flat form selects
 * an element rather than a row. Infinite arrays (Solidity's nested mappings)
 * are not flattened, so they are encodable and excluded. */
static bool is_flattened_row(const expr2tc &e)
{
  if (!is_array_type(e->type) || to_array_type(e->type).size_is_infinite)
    return false;

  if (is_index2t(e))
  {
    const expr2tc &src = to_index2t(e).source_value;
    return is_array_type(src->type) &&
           !to_array_type(src->type).size_is_infinite;
  }

  if (is_with2t(e))
    return is_flattened_row(to_with2t(e).source_value);

  if (is_if2t(e))
    return is_flattened_row(to_if2t(e).true_value) ||
           is_flattened_row(to_if2t(e).false_value);

  return false;
}

/* A read of @p row at @p i, pushed inside the row's own structure so that no
 * term for the row itself is needed: select-over-store for a `with`
 * (`(R WITH [j:=v])[i]` becomes `i == j ? v : R[i]`), distribution over an
 * `ite`, and the inner read first for a row read out of a deeper one.
 * Repeated, this drives the read down to an index chain
 * decompose_select_chain() can flatten. Nil when @p row is a plain select
 * chain, which that flattener already handles. */
static expr2tc
push_row_read(const type2tc &t, const expr2tc &row, const expr2tc &i)
{
  if (is_with2t(row))
  {
    const with2t &w = to_with2t(row);

    /* Compared one bit wider than either operand. A narrowing comparison
     * would let an out-of-range write alias an in-range read, so the widening
     * is unconditional rather than a branch nothing exercises. */
    unsigned w1 = i->type->get_width();
    unsigned w2 = w.update_field->type->get_width();
    type2tc common = get_uint_type((w1 > w2 ? w1 : w2) + 1);

    return if2tc(
      t,
      equality2tc(typecast2tc(common, i), typecast2tc(common, w.update_field)),
      w.update_value,
      index2tc(t, w.source_value, i));
  }

  if (is_if2t(row))
  {
    const if2t &c = to_if2t(row);
    return if2tc(
      t, c.cond, index2tc(t, c.true_value, i), index2tc(t, c.false_value, i));
  }

  /* A read out of a row that is itself read out of a deeper one: lower the
   * inner read first, so the subscript this level adds lands on a shape that
   * has somewhere to go. Only when the chain roots at a row -- otherwise
   * decompose_select_chain() already flattens it against a real array. The
   * root is a `with` or an `ite`, select_chain_root() having walked past every
   * index node, so the recursion always has an arm to take. */
  if (is_index2t(row) && is_flattened_row(select_chain_root(row)))
  {
    const index2t &in = to_index2t(row);
    return index2tc(t, push_row_read(row->type, in.source_value, in.index), i);
  }

  return expr2tc();
}

static expr2tc lower_flattened_row_select(const index2t &index)
{
  /* Only a read down to an element: a read that itself yields a row leaves the
   * unencodable shape in place, so there is nothing to gain by rewriting it.
   * That first test could not decide while array_may_propagate() stopped at
   * two dimensions -- a source that is itself a row makes the array at least
   * three deep -- and lifting that bound is what puts it in play. */
  if (is_array_type(index.type) || !is_flattened_row(index.source_value))
    return expr2tc();

  return push_row_read(index.type, index.source_value, index.index);
}

/* Name every element of @p row, a row being written whole, as a store of the
 * corresponding read out of it. Correct whatever the row denotes -- the read
 * is of the row expression itself -- which is what makes it the general case
 * behind decompose_stores()' in-place fast path. The caller has checked that
 * the row's stride is a compile-time constant, which makes every extent it
 * enumerates one too. */
void smt_solver_baset::expand_row_stores(
  const expr2tc &row,
  const expr2tc &offset,
  std::vector<flat_storet> &stores)
{
  const array_type2t &rowtype = to_array_type(row->type);
  const type2tc &dom = offset->type;
  const bool nested = is_array_type(rowtype.subtype);

  const BigInt stride =
    nested ? to_constant_int2t(row_stride(rowtype.subtype)).value : BigInt(1);
  BigInt n = to_constant_int2t(rowtype.array_size).value;
  for (BigInt k = 0; k < n; k = k + 1)
  {
    expr2tc off = add2tc(dom, offset, constant_int2tc(dom, k * stride));
    expr2tc elem =
      index2tc(rowtype.subtype, row, constant_int2tc(index_type2(), k));
    if (nested)
      expand_row_stores(elem, off, stores);
    else
      stores.push_back({off, elem});
  }
}

/* Decompose an array `with` into the flat element updates it denotes, oldest
 * first, and give back the array the chain is rooted at. @p offset is the flat
 * position of @p expr's own base within the outermost flattened array.
 *
 * decompose_store_chain() walks only the newest update's spine, so a row
 * carrying more than one update -- which is what propagating a
 * multi-dimensional array composes out of `a[1][0] = 5; a[1][1] = 4;` -- keeps
 * its last store and silently loses the rest. This walks the chain *and* each
 * row it updates. A row whose own chain is rooted at exactly the row being
 * replaced is updated in place, which keeps the ordinary `a[i][j] = v` a
 * single store; any other row is written out element by element. */
bool smt_solver_baset::decompose_stores(
  const expr2tc &expr,
  const expr2tc &offset,
  std::vector<flat_storet> &stores,
  expr2tc &base)
{
  if (!is_with2t(expr))
  {
    base = expr;
    return true;
  }

  const with2t &w = to_with2t(expr);
  if (!decompose_stores(w.source_value, offset, stores, base))
    return false;

  const type2tc &dom = offset->type;
  expr2tc field = typecast2tc(dom, w.update_field);

  if (!is_array_type(w.update_value->type))
  {
    stores.push_back({add2tc(dom, offset, field), w.update_value});
    return true;
  }

  const expr2tc stride = row_stride(w.update_value->type);
  if (!is_constant_int2t(stride))
    return false;

  expr2tc origin =
    add2tc(dom, offset, mul2tc(dom, field, typecast2tc(dom, stride)));

  const expr2tc &rowbase = with_chain_base(w.update_value);
  if (
    is_index2t(rowbase) && to_index2t(rowbase).source_value == w.source_value &&
    to_index2t(rowbase).index == w.update_field)
  {
    expr2tc rowbase_out;
    return decompose_stores(w.update_value, origin, stores, rowbase_out);
  }

  expand_row_stores(w.update_value, origin, stores);
  return true;
}

smt_astt smt_solver_baset::convert_native_lambda(
  const array_lambda2t &lambda,
  const expr2tc &array,
  smt_sortt sort)
{
  // A flattener may hold an array of tuples or of arrays as several terms.
  const type2tc &element = to_array_type(array->type).subtype;
  if (
    !has_native_lambdas() ||
    !(is_number_type(element) || is_bool_type(element)))
    return nullptr;
  // The array's own index domain, narrower than the binder if the size is.
  const expr2tc index = symbol2tc(
    unsignedbv_type2tc(sort->get_domain_width()),
    fmt::format("__ESBMC_quantifier_{}", quantifier_counter++));
  expr2tc body = lambda.body->clone();
  replace_name_in_body(
    lambda.binder, typecast2tc(lambda.binder->type, index), body);
  const array_type2t &type = to_array_type(array->type);
  // Elements past the end stay unconstrained.
  if (!is_nil_expr(type.array_size))
    body = if2tc(
      type.subtype,
      lessthan2tc(
        typecast2tc(size_type2(), index),
        typecast2tc(size_type2(), type.array_size)),
      body,
      index2tc(type.subtype, array, index));
  return mk_array_lambda(convert_ast(index), convert_ast(body), sort);
}

smt_astt smt_solver_baset::convert_array_lambda(const expr2tc &expr)
{
  // Reads reduce in the simplifier; only a use of the whole array gets
  // here. Name it and define every element with a quantifier.
  const array_lambda2t &lambda = to_array_lambda2t(expr);
  // Spelling out the elements instead measured slower on TRUE tasks
  // (k-induction re-encodes them every step), as slow as unwinding.
  const expr2tc array = symbol2tc(
    expr->type, fmt::format("__ESBMC_array_lambda_{}", quantifier_counter));
  const smt_astt a = convert_ast(array);
  if (a->constrained_at_recorded_indexes())
  {
    ++quantifier_counter;
    flattened_lambdas.push_back({expr, a, ctx_level, {}});
    return a;
  }
  if (smt_astt native = convert_native_lambda(lambda, array, a->sort))
    return native;
  const expr2tc bound = symbol2tc(
    lambda.binder->type,
    fmt::format("__ESBMC_quantifier_{}", quantifier_counter++));
  expr2tc body = lambda.body->clone();
  replace_name_in_body(lambda.binder, bound, body);
  const array_type2t &arr_type = to_array_type(expr->type);
  const expr2tc element = index2tc(arr_type.subtype, array, bound);
  expr2tc definition = equality2tc(element, body);
  // The solver narrows the index to the bits the size needs, so indices
  // past the end alias real elements: define only those inside it.
  if (!is_nil_expr(arr_type.array_size))
  {
    const expr2tc zero = gen_zero(bound->type);
    const expr2tc size = typecast2tc(bound->type, arr_type.array_size);
    definition = implies2tc(
      and2tc(lessthanequal2tc(zero, bound), lessthan2tc(bound, size)),
      definition);
  }
  assert_ast(
    mk_quantifier(true, {convert_ast(bound)}, convert_ast(definition)));
  return a;
}

/* A whole row of a flattened multi-dimensional array read as a value (`s =
 * a[k]` with `s` itself an array) has no term of its own: the flat select
 * yields an element. Build the row from its elements instead, each a read the
 * flattener encodes. Nil when the row's length is not a constant. */
static expr2tc materialize_flattened_row(const expr2tc &row)
{
  const array_type2t &type = to_array_type(row->type);
  if (is_nil_expr(type.array_size) || !is_constant_int2t(type.array_size))
    return expr2tc();
  const uint64_t size = to_constant_int2t(type.array_size).value.to_uint64();
  std::vector<expr2tc> elements;
  elements.reserve(size);
  for (uint64_t i = 0; i < size; ++i)
    elements.push_back(
      index2tc(type.subtype, row, constant_int2tc(index_type2(), BigInt(i))));
  return constant_array2tc(row->type, elements);
}

void smt_solver_baset::define_flattened_lambda_at(size_t i, const expr2tc &idx)
{
  const smt_astt array = flattened_lambdas[i].array;
  const expr2tc lambda_expr = flattened_lambdas[i].lambda;
  const array_lambda2t &lambda = to_array_lambda2t(lambda_expr);

  // Split a flattened index into one subscript per dimension.
  std::vector<expr2tc> subscripts;
  expr2tc rest = idx;
  for (type2tc row = to_array_type(lambda_expr->type).subtype;
       is_array_type(row);
       row = to_array_type(row).subtype)
  {
    const expr2tc stride = typecast2tc(idx->type, row_stride(row));
    subscripts.push_back(div2tc(idx->type, rest, stride));
    rest = modulus2tc(idx->type, rest, stride);
  }
  subscripts.push_back(rest);

  expr2tc value = lambda.body->clone();
  replace_name_in_body(
    lambda.binder, typecast2tc(lambda.binder->type, subscripts[0]), value);
  for (size_t d = 1; d < subscripts.size(); ++d)
    value = index2tc(to_array_type(value->type).subtype, value, subscripts[d]);
  simplify(value);
  assert_ast(array->select(this, idx)->eq(this, convert_ast(value)));
}

void smt_solver_baset::define_flattened_lambdas_from(size_t first)
{
  for (size_t i = flattened_lambdas.size(); i-- > first;)
  {
    // Converting a value may register the lambdas nested in it.
    const size_t registered = flattened_lambdas.size();
    const array_ast *array = array_downcast(flattened_lambdas[i].array);
    for (const expr2tc &idx : array->array_ctx->joined_indexes(array))
      if (flattened_lambdas[i].defined.emplace(idx, ctx_level).second)
        define_flattened_lambda_at(i, idx);
    define_flattened_lambdas_from(registered);
  }
}

void smt_solver_baset::define_flattened_lambdas()
{
  // A lambda reads only older arrays, so newest first, one pass defines every
  // element that is read. Running to a fixpoint need not end: an overlapping
  // copy reads each index shifted, and a phi shares that index with the lambda.
  // --partial-order may convert a read before the older array's definition,
  // which then needs a pass per lambda in the worst case.
  size_t passes =
    options.get_bool_option("partial-order") ? flattened_lambdas.size() : 1;
  while (passes-- > 0)
    define_flattened_lambdas_from(0);
}

smt_astt smt_solver_baset::convert_array_index(const expr2tc &expr)
{
  const index2t &index = to_index2t(expr);

  /* A `with` or `ite` over a row of a flattened multi-dimensional array has no
   * term of its own, so push the read inside it rather than building one. */
  expr2tc lowered = lower_flattened_row_select(index);
  if (!is_nil_expr(lowered))
    return convert_ast(lowered);

  if (is_flattened_row(expr))
  {
    expr2tc row = materialize_flattened_row(expr);
    if (!is_nil_expr(row))
      return convert_ast(row);
  }

  expr2tc src_value = index.source_value;

  expr2tc newidx;
  if (selects_flattened_dimension(index))
  {
    // Finite multi-dimensional arrays: flatten via decompose_select_chain.
    newidx = decompose_select_chain(expr, src_value);
  }
  else
  {
    // Single-level index, or infinite arrays (nested Solidity mappings) —
    // use direct select without flattening.
    newidx = fix_array_idx(index.index, index.source_value->type);
  }

  // Firstly, if it's a string, shortcircuit.
  if (is_constant_string2t(index.source_value))
  {
    smt_astt tmp = convert_ast(src_value);
    return tmp->select(this, newidx);
  }

  smt_astt a = convert_ast(src_value);
  a = a->select(this, newidx);

  if (auto it = stored_fp_bits.find(expr); it != stored_fp_bits.end())
    fp_bits.insert({a, {it->second.first, ctx_level}});

  const type2tc &arrsubtype =
    is_vector_type(index.source_value->type)
      ? to_vector_type(index.source_value->type).subtype
      : to_array_type(index.source_value->type).subtype;
  if (is_bool_type(arrsubtype) && !array_api->supports_bools_in_arrays)
    return make_bit_bool(a);

  return a;
}

smt_astt smt_solver_baset::convert_array_store(const expr2tc &expr)
{
  const with2t &with = to_with2t(expr);
  expr2tc update_val = with.update_value;
  expr2tc newidx;

  if (
    is_array_type(with.type) &&
    is_array_type(to_array_type(with.type).subtype) &&
    !to_array_type(with.type).size_is_infinite)
  {
    // Finite multi-dimensional arrays: flatten into a single array with an
    // extended domain. Prefer the element-wise decomposition, which keeps
    // every store a row carries; decompose_store_chain() keeps only the last.
    type2tc dom =
      make_array_domain_type(to_array_type(flatten_array_type(with.type)));
    std::vector<flat_storet> stores;
    expr2tc base;
    if (decompose_stores(expr, gen_zero(dom), stores, base))
    {
      const bool bools_as_bv =
        is_bool_type(get_flattened_array_subtype(expr->type)) &&
        !array_api->supports_bools_in_arrays;

      smt_astt src = convert_ast(base);
      for (const flat_storet &s : stores)
      {
        expr2tc idx = s.index;
        simplify(idx);
        expr2tc val = bools_as_bv
                        ? expr2tc(typecast2tc(get_uint_type(1), s.value))
                        : s.value;
        src = src->update(this, ir_ieee_api->stored(val), 0, idx);
      }
      return src;
    }

    newidx = decompose_store_chain(expr, update_val);
  }
  else
  {
    // Single-level arrays, or infinite arrays (including nested infinite arrays
    // used by Solidity nested mappings) — use direct index.
    newidx = fix_array_idx(with.update_field, with.type);
  }

  smt_astt src;
  smt_astt update;
  // A vector is encoded as an array too (convert_sort).
  const type2tc &subtype = array_or_vector_subtype(expr->type);

  // Workaround for bools-in-arrays.
  if (is_bool_type(subtype) && !array_api->supports_bools_in_arrays)
  {
    expr2tc cast = typecast2tc(get_uint_type(1), update_val);
    update = convert_ast(cast);
  }
  else
  {
    update = ir_ieee_api->stored(update_val);
  }

  src = convert_ast(with.source_value);
  return src->update(this, update, 0, newidx);
}

type2tc smt_solver_baset::flatten_array_type(const type2tc &type)
{
  // If vector, convert to array
  if (is_vector_type(type))
    return array_type2tc(
      to_vector_type(type).subtype, to_vector_type(type).array_size, false);

  // If this is not an array, we return an array of size 1
  if (!is_array_type(type))
    return array_type2tc(type, gen_one(int_type2()), false);

  // Don't touch these
  if (to_array_type(type).size_is_infinite)
    return type;

  // No need to handle one dimensional arrays
  if (!is_array_type(to_array_type(type).subtype))
    return type;

  type2tc subtype = get_flattened_array_subtype(type);
  assert(is_array_type(to_array_type(type).subtype));

  /* A VLA size keeps its own type (int, long, ...) and a constant level over a
   * variably-modified element is an int, so the product is taken in size_t:
   * any narrower type wraps or truncates the stride (R61). Every nil
   * array_size is built alongside size_is_infinite, and an infinite outer
   * level returned above, so none reached here carries one (#7481). The
   * outermost level needs no padding: nothing strides over it. */
  const expr2tc &outer = to_array_type(type).array_size;
  assert(!is_nil_expr(outer));
  const expr2tc stride = row_stride(to_array_type(type).subtype);
  expr2tc arr_size;
  if (is_constant_int2t(outer) && is_constant_int2t(stride))
    arr_size = size_constant(
      to_constant_int2t(outer).value * to_constant_int2t(stride).value);
  else
  {
    arr_size = mul2tc(
      size_type2(),
      typecast2tc(size_type2(), outer),
      typecast2tc(size_type2(), stride));
    simplify(arr_size);
  }
  return array_type2tc(subtype, arr_size, false);
}

static expr2tc constant_index_into_array(const expr2tc &array, uint64_t idx)
{
  assert(is_array_type(array));

  const array_type2t &arr_type = to_array_type(array->type);
  const expr2tc &arr_size = arr_type.array_size;
  assert(arr_size);
  assert(is_constant_int2t(arr_size));

  if (is_constant_array_of2t(array))
  {
    assert(idx < to_constant_int2t(arr_size).value);
    return to_constant_array_of2t(array).initializer;
  }

  if (is_constant_array2t(array))
  {
    assert(idx < to_constant_int2t(arr_size).value);
    return to_constant_array2t(array).datatype_members[idx];
  }

  return index2tc(
    arr_type.subtype, array, constant_int2tc(arr_size->type, idx));
}

type2tc smt_solver_baset::get_flattened_array_subtype(const type2tc &type)
{
  // Get the subtype of an array, ensuring that any intermediate arrays have
  // been flattened.

  // For infinite arrays of arrays (nested Solidity mappings), do NOT flatten
  // past the first level — each level uses its own SMT array sort.
  if (
    is_array_type(type) && to_array_type(type).size_is_infinite &&
    is_array_type(to_array_type(type).subtype))
    return to_array_type(type).subtype;

  // A vector inside an array is the element, not a flattened dimension.
  if (is_vector_type(type))
    return to_vector_type(type).subtype;

  type2tc type_rec = type;
  while (is_array_type(type_rec))
    type_rec = to_array_type(type_rec).subtype;

  // type_rec is now the base type.
  return type_rec;
}

smt_resultt smt_solver_baset::dec_solve_assuming(const ast_vec &)
{
  log_error("{} does not support solving under assumptions", solver_text());
  abort();
}

bool smt_solver_baset::is_unsat_assumption(smt_astt)
{
  log_error("{} does not support unsat assumptions", solver_text());
  abort();
}

void smt_solver_baset::close_int_to_ptr()
{
  close_int_to_ptr_objects();
  close_ptr_eq_sites();
}

void smt_solver_baset::pre_solve()
{
  // A new solve produces a fresh model; drop memoised l_get values.
  l_get_cache.clear();
  get_ast_cache.clear();

  close_int_to_ptr();
  define_flattened_lambdas();

  // NB: always perform tuple constraint adding first, as it covers tuple
  // arrays too, and might end up generating more ASTs to be encoded in
  // the array api class.
  tuple_api->add_tuple_constraints_for_solving();
  array_api->add_array_constraints_for_solving();
}

/* An element get_index_value() read from the model is a value already. Walking
 * its operands would query the object inside an address_of: a function aborts,
 * data prints as &0. A symbol element (NULL, INVALID<n>) is returned as is. */
std::optional<expr2tc>
smt_solver_baset::get_index(const expr2tc &expr, expr2tc &res)
{
  std::optional<expr2tc> v = get_index_value(expr, res);
  if (!v && res != expr)
    v = is_symbol2t(res) ? res : get(res);
  return v;
}

/* get()'s index_id case: read one element out of the solver's array model
 * rather than materialising the whole array. Nullopt where the case falls
 * through to get()'s generic tail, having possibly rewritten @p res. */
std::optional<expr2tc>
smt_solver_baset::get_index_value(const expr2tc &expr, expr2tc &res)
{
  // If we try to get an index from the solver, it will first
  // return the whole array and then get the index, we can
  // do better and call get_array_element directly
  index2t index = to_index2t(res);

  /* Same lowering convert_array_index() applies: a row of a flattened array
     has no term, so convert_ast() below cannot be handed one. get() resolves
     the ite this produces by asking the solver for its condition. */
  expr2tc lowered = lower_flattened_row_select(index);
  if (!is_nil_expr(lowered))
    return get(lowered);

  expr2tc src_value = index.source_value;

  expr2tc newidx;
  if (selects_flattened_dimension(index))
  {
    newidx = decompose_select_chain(expr, src_value);
  }
  else
  {
    newidx = fix_array_idx(index.index, index.source_value->type);
  }

  // if the source value is a constant, there's no need to
  // call the array api
  if (is_constant_number(src_value))
    return src_value;

  // Convert the idx, it must be an integer
  expr2tc idx = get(newidx);
  if (is_constant_int2t(idx))
  {
    smt_astt array = term_of(src_value);
    // idx is flattened, so a nested array's value is indexed row by row.
    if (!array)
      return value_of(expr);

    // Retrieve the element
    if (is_tuple_array_ast_type(src_value->type))
      res = tuple_api->tuple_get_array_elem(
        array, to_constant_int2t(idx).value.to_uint64(), res->type);
    else
      res = array_api->get_array_elem(
        array,
        to_constant_int2t(idx).value.to_uint64(),
        is_vector_type(res->type) ? res->type
                                  : get_flattened_array_subtype(res->type));

    // If we got a nil result, return original expression
    if (is_nil_expr(res))
      return expr;
  }

  // TODO: Give up, then what?
  return std::nullopt;
}

/* Marks @p expr as being read from the model; reads nest, and the outermost
 * one is named. */
class model_readt
{
public:
  model_readt(expr2tc &reading, const expr2tc &expr)
    : reading(reading), was(reading)
  {
    if (is_nil_expr(reading))
      reading = expr;
  }
  ~model_readt()
  {
    reading = was;
  }

private:
  expr2tc &reading;
  const expr2tc was;
};

expr2tc smt_solver_baset::get(const expr2tc &expr)
{
  model_readt reading(reading_model, expr);

  if (is_constant_number(expr))
    return expr;

  if (is_symbol2t(expr) && to_symbol2t(expr).thename == "NULL")
    return expr;

  expr2tc res = expr;

  // Special cases:
  switch (res->expr_id)
  {
  case expr2t::index_id:
    if (auto v = get_index(expr, res))
      return *v;
    break;

  case expr2t::with_id:
  {
    // This will be converted
    const with2t &with = to_with2t(res);
    expr2tc update_val = with.update_value;

    if (
      is_array_type(with.type) &&
      is_array_type(to_array_type(with.type).subtype) &&
      !to_array_type(with.type).size_is_infinite)
    {
      decompose_store_chain(expr, update_val);
    }

    /* Try to construct a constant struct when we handle
     * struct type "with" expr2tc
     *
     * Simplify the source value. If it is a constant,
     * we will replace the corresponding update value
     * i.e. S = {.x=0, .y=0}; S = S WITH [x:=1];
     * Reduced to this: S = {.x=1, .y=0}
     */
    if (is_struct_type(with.type))
    {
      expr2tc source = get(with.source_value);
      if (is_constant_struct2t(source))
      {
        std::vector<expr2tc> members;
        constant_struct2t s = to_constant_struct2t(source);
        const constant_string2t &update_name =
          to_constant_string2t(with.update_field);
        for (size_t i = 0; i < s.datatype_members.size(); i++)
        {
          irep_idt name = to_struct_type(with.type).member_names[i];
          if (update_name.value == name)
            members.push_back(update_val);
          else
            members.push_back(s.datatype_members[i]);
        }

        return get(constant_struct2tc(with.type, members));
      }
    }

    /* This function get() is only used to obtain assigned values to the RHS of
     * SSA_step assignments in order to generate counter-examples. with2t
     * expressions for these RHS are only generated during the transformations
     * performed by symex_assign(), which from the counter-example's point of
     * view behave like no-ops as the RHS of counter-example assignments should
     * only show the concretely updated value in expressions of composite type.
     * Thus, there is no need to construct the full with2t expression here,
     * since it can't sensibly be interpreted anyways due to simplification
     * during convert_ast().
     *
     * Thereby we also do not have to care about cases when src->type and the
     * constructed with2t's source's type differ, e.g., arrays of differing
     * sizes would be constructed for regression/esbmc/loop_unroll_incr_true. */
    return get(update_val);
  }

  case expr2t::address_of_id:
    return res;

  case expr2t::overflow_id:
  case expr2t::pointer_offset_id:
  case expr2t::same_object_id:
  case expr2t::symbol_id:
    return get_by_type(res);

  case expr2t::member_id:
  {
    const member2t &mem = to_member2t(res);
    expr2tc mem_src = mem.source_value;

    if (is_symbol2t(mem_src) && !is_pointer_type(expr) && !is_struct_type(expr))
    {
      return get_by_type(res);
    }
    else if (is_array_type(expr))
    {
      return get_by_type(res);
    }

    simplify(res);
    return res;
  }

  case expr2t::if_id:
  {
    // Special case for ternary if, for cases when we are updating the member
    // of a struct (SSA indexes are omitted):
    //
    // d2 == (!(SAME-OBJECT(pd, &d1)) ? (d2 WITH [a:=0]) : d2)
    //
    // i.e., update the field 'a' of 'd2', if a given condition holds,
    // otherwise, do nothing.

    // The problem of relying on the simplification code is because the type of
    // the ternary is a struct, and if the condition holds, we extract the
    // update value from the WITH expression, in this case '0', and cast it to
    // struct. So now we try to query the solver for which side is used and
    // we return it, without casting to the ternary if type.
    if2t i = to_if2t(res);

    // c is null when the solver produced no value for the condition (e.g. it
    // still contains a quantifier); fall through to the operand recursion
    // below, which handles unresolved sub-expressions.
    expr2tc c = get(i.cond);
    if (c)
    {
      if (is_true(c))
        return get(i.true_value);

      if (is_false(c))
        return get(i.false_value);
    }
  }

  default:;
  }

  if (is_array_type(expr->type))
  {
    // Resolve symbolic array_size fields to the concrete values the solver
    // assigned them. Functional rewrite: build a new array_type if any size
    // changed, then rebuild res with that type. Mirrors the original two-level
    // walk (outer array + its immediate subtype if also array); preserves the
    // historic behaviour of not recursing further.
    auto resolve_size = [this](const expr2tc &s) {
      if (!is_nil_expr(s) && is_symbol2t(s))
        return get(s);
      return s;
    };

    const array_type2t &outer = to_array_type(res->type);
    expr2tc new_outer_size = resolve_size(outer.array_size);
    type2tc new_subtype = outer.subtype;
    if (is_array_type(new_subtype))
    {
      const array_type2t &inner = to_array_type(new_subtype);
      expr2tc new_inner_size = resolve_size(inner.array_size);
      if (new_inner_size != inner.array_size)
        new_subtype =
          array_type2tc(inner.subtype, new_inner_size, inner.size_is_infinite);
    }
    if (new_outer_size != outer.array_size || new_subtype != outer.subtype)
    {
      type2tc new_type =
        array_type2tc(new_subtype, new_outer_size, outer.size_is_infinite);
      res = res->with_type(new_type);
    }
  }

  // Recurse on operands
  bool have_all = true;
  bool has_null_operands = false;

  res->Foreach_operand([this, &have_all, &has_null_operands](expr2tc &e) {
    if (!e)
    {
      has_null_operands = true;
      have_all = false;
      return;
    }

    expr2tc new_e = get(e);
    if (new_e)
      e = new_e;
    else
      have_all = false;
  });

  // If we have null operands, return early to avoid crashes in simplify()
  if (has_null_operands)
    return expr;

  // Only simplify if all operands are valid
  if (have_all)
    simplify(res);

  return res;
}

expr2tc smt_solver_baset::get_by_ast(const type2tc &type, smt_astt a)
{
  auto cached = get_ast_cache.find(a);
  if (cached != get_ast_cache.end() && cached->second.first == type)
    return cached->second.second;

  expr2tc res = get_by_ast_uncached(type, a);
  get_ast_cache[a] = {type, res};
  return res;
}

expr2tc smt_solver_baset::get_by_ast_uncached(const type2tc &type, smt_astt a)
{
  switch (type->type_id)
  {
  case type2t::bool_id:
  {
    // A null expr2tc is the established "solver produced no value" signal; the
    // get() callers already treat it as unresolved (see #6191).
    tvt val = get_bool(a);
    if (val.is_unknown())
      return expr2tc();
    return val.is_true() ? gen_true_expr() : gen_false_expr();
  }

  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
  case type2t::fixedbv_id:
    if (!has_bv_value(a))
      return expr2tc();
    return get_by_value(type, get_bv(a, is_signedbv_type(type)));

  case type2t::floatbv_id:
    if (int_encoding)
    {
      BigInt numerator;
      BigInt denominator;
      if (get_rational(a, numerator, denominator))
      {
        ieee_floatt ieee_val(ieee_float_spect::double_precision());
        ieee_val.from_double(
          convert_rational_to_double(numerator, denominator));
        ieee_val.change_spec(ieee_float_spect(to_floatbv_type(type)));
        return constant_floatbv2tc(ieee_val);
      }
      return expr2tc();
    }
    return constant_floatbv2tc(fp_api->get_fpbv(a));

  case type2t::complex_id:
  case type2t::struct_id:
  case type2t::pointer_id:
    return tuple_api->tuple_get(type, a);

  case type2t::union_id:
  {
    expr2tc uint_rep =
      get_by_ast(get_uint_type(type_byte_size_bits(type).to_uint64()), a);
    std::vector<expr2tc> members;
    /* TODO: this violates the assumption in the rest of ESBMC that
     *       constant_union2t only have at most 1 member initializer.
     *       Maybe it makes sense to go for one of the largest ones instead of
     *       all members? */
    for (const type2tc &member_type : to_union_type(type).members)
    {
      expr2tc cast = bitcast2tc(
        member_type,
        union_member_bits(
          uint_rep, type_byte_size_bits(member_type).to_uint64()));
      simplify(cast);
      members.push_back(cast);
    }
    return constant_union2tc(
      type, "" /* TODO: which field assigned last? */, members);
  }

  case type2t::array_id:
    return get_array(type, a);

  case type2t::vector_id:
  {
    expr2tc arr = get_array(flatten_array_type(type), a);
    return constant_vector2tc(type, to_constant_array2t(arr).datatype_members);
  }

  default:
    if (!options.get_bool_option("non-supported-models-as-zero"))
    {
      log_error(
        "Unimplemented type'd expression ({}) in smt get",
        fmt::underlying(type->type_id));
      abort();
    }
    else
    {
      log_warning(
        "Unimplemented type'd expression ({}) in smt get. Returning zero!",
        fmt::underlying(type->type_id));
      return gen_zero(type);
    }
  }
}

// Convert a rational number represented by two BigInts into a IEEE 754 double.
// This replaces the previous std::stod-based approach which could not cope
// with extremely large/small numerators or denominators exposed by --ir mode.
double smt_solver_baset::convert_rational_to_double(
  const BigInt &numerator,
  const BigInt &denominator)
{
  constexpr size_t INITIAL_BUFFER_SIZE = 1024;
  constexpr size_t MAX_BUFFER_SIZE = 100000;

  // Start with the legacy fixed-size buffers.
  std::vector<char> num_buffer(INITIAL_BUFFER_SIZE, '\0');
  std::vector<char> den_buffer(INITIAL_BUFFER_SIZE, '\0');

  // Populate the buffer with the decimal representation of `value`, growing the
  // buffer as needed. We keep the legacy fixed-size path to avoid extra
  // allocations on the common fast path.
  auto ensure_string = [&](const BigInt &value, std::vector<char> &buffer) {
    while (true)
    {
      // 1) Try to reuse the current buffer (may already be large).
      if (!buffer.empty())
      {
        char *result = value.as_string(buffer.data(), buffer.size(), 10);

        if (result != nullptr)
        {
          // 1a) as_string returns a pointer to the first digit; copy it
          // forward.
          size_t len = strnlen(result, buffer.size());
          if (len > 0 && len < buffer.size())
          {
            // Include the trailing '\0' so later std::stod sees the number.
            for (size_t i = 0; i <= len; ++i)
              buffer[i] = result[i];
            return true;
          }
        }
      }

      // 2) Need a larger buffer: estimate required digits (+ sign + '\0').
      size_t required = static_cast<size_t>(value.digits(10)) + 2;
      size_t next_size = buffer.size() * 2;
      if (next_size < required)
        next_size = required;
      if (next_size == 0)
        next_size = INITIAL_BUFFER_SIZE;
      if (next_size > MAX_BUFFER_SIZE)
        return false;

      // 3) Grow buffer and retry.
      buffer.assign(next_size, '\0');
    }
  };

  // Extract decimal strings for numerator/denominator (with fallback).
  bool num_ok = ensure_string(numerator, num_buffer);
  bool den_ok = ensure_string(denominator, den_buffer);

  if (!num_ok || !den_ok)
  {
    // If conversion still fails, keep legacy behaviour: approximate sign.
    bool num_positive = !numerator.is_zero();
    bool den_positive = !denominator.is_zero();

    if (num_positive && den_positive)
    {
      log_warning(
        "BigInt as_string() failed for very small rational - returning minimal "
        "positive value");
      return DBL_MIN;
    }
    else
    {
      log_warning("BigInt as_string() failed and cannot determine sign");
      return 0.0;
    }
  }

  size_t num_len = strnlen(num_buffer.data(), num_buffer.size());
  size_t den_len = strnlen(den_buffer.data(), den_buffer.size());

  if (num_len >= num_buffer.size() - 1 || den_len >= den_buffer.size() - 1)
  {
    // Bail out if we still risk truncation.
    log_warning(
      "BigInt to string conversion may have been truncated - buffer too small");
    return 0.0;
  }

  bool numerator_negative = numerator.is_negative();
  bool denominator_negative = denominator.is_negative();

  BigInt num_abs = numerator;
  if (numerator_negative)
    num_abs.negate();

  BigInt den_abs = denominator;
  if (denominator_negative)
    den_abs.negate();

  if (den_abs.is_zero())
  {
    log_warning("Encountered rational with zero denominator during conversion");
    return 0.0;
  }

  BigInt quotient;
  BigInt remainder;
  BigInt::div(num_abs, den_abs, quotient, remainder);

  // Use ieee_floatt to map arbitrarily large integers onto the nearest double.

  ieee_floatt quotient_ieee(ieee_float_spect::double_precision());
  quotient_ieee.from_integer(quotient);
  double quotient_double = quotient_ieee.to_double();

  bool result_positive = !(numerator_negative ^ denominator_negative);

  if (std::isinf(quotient_double))
    return result_positive ? std::numeric_limits<double>::infinity()
                           : -std::numeric_limits<double>::infinity();

  // Only a finite number of fractional bits affects a double. We accumulate a
  // few extra guard bits so that rounding to nearest double later is stable.
  constexpr unsigned guard_bits = 10;
  const unsigned max_fraction_bits =
    std::numeric_limits<double>::digits + guard_bits;

  long double fraction = 0.0L;
  long double factor = 0.5L;

  for (unsigned i = 0; i < max_fraction_bits && !remainder.is_zero(); ++i)
  {
    remainder *= 2;
    if (remainder.compare(den_abs) >= 0)
    {
      remainder -= den_abs;
      fraction += factor;
    }
    factor *= 0.5L;
  }

  // Combine integer and fractional part using long double to minimize rounding
  // error before the final cast back to double.
  long double total = static_cast<long double>(quotient_double) + fraction;
  double result = static_cast<double>(total);

  if (result == 0.0 && !num_abs.is_zero())
  {
    double min_positive = std::numeric_limits<double>::denorm_min();
    result = result_positive ? min_positive : -min_positive;
    return result;
  }

  if (!result_positive)
    result = -result;

  return result;
}

bool smt_solver_baset::has_term(const expr2tc &expr)
{
  if (is_symbol2t(expr))
    return true;
  return smt_cache.find(expr) != smt_cache.end();
}

smt_astt smt_solver_baset::term_of(const expr2tc &expr)
{
  if (has_term(expr))
    return convert_ast(expr);
  if (is_index2t(expr))
    return is_tuple_ast_type(expr) ? tuple_element_term(expr)
                                   : infinite_array_row_term(to_index2t(expr));
  if (
    is_pointer_object2t(expr) || is_pointer_offset2t(expr) ||
    is_pointer_capability2t(expr))
  {
    smt_astt pointer = term_of(*expr->get_sub_expr(0));
    return pointer ? pointer->project(
                       this,
                       is_pointer_object2t(expr)   ? 0
                       : is_pointer_offset2t(expr) ? 1
                                                   : 2)
                   : nullptr;
  }
  if (!is_member2t(expr) || is_union_type(to_member2t(expr).source_value))
    return nullptr;
  const member2t &member = to_member2t(expr);
  smt_astt source = term_of(member.source_value);
  return source
           ? source->project(
               this,
               get_member_name_field(member.source_value->type, member.member))
           : nullptr;
}

/* An infinite array of arrays (a nested Solidity mapping) is not flattened, so
 * a row of it has an array sort of its own: select it at the index's model
 * value. */
smt_astt smt_solver_baset::infinite_array_row_term(const index2t &index)
{
  const type2tc &src_type = index.source_value->type;
  if (
    !is_array_type(index.type) || !is_array_type(src_type) ||
    !to_array_type(src_type).size_is_infinite)
    return nullptr;
  smt_astt source = term_of(index.source_value);
  const expr2tc idx = get(index.index);
  if (!source || !is_constant_int2t(idx))
    return nullptr;
  return source->select(this, fix_array_idx(idx, src_type));
}

/* An element read only through a symbolic index has no term of its own. The
 * symbol flattener constrains what it selects, which a model read may not do.
 */
smt_astt smt_solver_baset::tuple_element_term(const expr2tc &expr)
{
  const index2t &index = to_index2t(expr);
  expr2tc array = index.source_value;
  const expr2tc idx = get(
    selects_flattened_dimension(index)
      ? decompose_select_chain(expr, array)
      : fix_array_idx(index.index, array->type));
  smt_astt source = term_of(array);
  if (
    !source || !is_constant_int2t(idx) ||
    options.get_bool_option("tuple-sym-flattener"))
    return nullptr;
  return source->element_in_model(this, idx);
}

/* Converting an expression the encoding never saw builds new formula, and some
 * conversions assert side constraints, which discards the model being read
 * (#8097). Its value is computed from its operands' values instead, following
 * what the conversion would have encoded. */
expr2tc smt_solver_baset::value_of(const expr2tc &expr)
{
  if (is_nil_expr(expr) || is_constant_number(expr) || is_address_of2t(expr))
    return expr;

  if (has_term(expr))
    return is_index2t(expr) ? get(expr) : get_by_type(expr);

  auto operand_values = [this](expr2tc res) {
    res->Foreach_operand([this](expr2tc &e) {
      if (is_nil_expr(e))
        return;
      expr2tc v = value_of(e);
      if (!is_nil_expr(v))
        e = v;
    });
    return res;
  };

  switch (expr->expr_id)
  {
  case expr2t::index_id:
    if (has_term(to_index2t(expr).source_value))
      return get(expr);
    break;

  case expr2t::overflow_id:
  {
    // The flag reads its operand's arithmetic, which the operand's own value
    // folds away and migrate_expr_back cannot print; read the arithmetic's
    // sides instead, which overflow2t::do_simplify folds.
    expr2tc res = overflow2tc(operand_values(to_overflow2t(expr).operand));
    simplify(res);
    return res;
  }

  case expr2t::member_id:
  {
    // Read as convert_member() encodes it: a field of the source's tuple, or
    // the member's bits of the union's.
    const expr2tc &source = to_member2t(expr).source_value;
    if (is_union_type(source))
    {
      const expr2tc bits = bitcast2tc(
        get_uint_type(type_byte_size_bits(source->type).to_uint64()), source);
      return value_of(bitcast2tc(
        expr->type,
        union_member_bits(bits, type_byte_size_bits(expr->type).to_uint64())));
    }
    [[fallthrough]];
  }
  case expr2t::pointer_object_id:
  case expr2t::pointer_offset_id:
  case expr2t::pointer_capability_id:
    if (smt_astt field = term_of(expr))
      return get_by_ast(expr->type, field);
    break;

  case expr2t::bitcast_id:
  {
    const expr2tc &from = to_bitcast2t(expr).from;
    if (!is_bv_type(from) && !is_union_type(from))
      break;
    // A union's term is its bits.
    const expr2tc bits =
      is_union_type(from) && has_term(from)
        ? get_by_ast(
            get_uint_type(type_byte_size_bits(from->type).to_uint64()),
            convert_ast(from))
        : value_of(from);
    if (!is_constant_int2t(bits))
      break;
    expr2tc value = value_from_bits(
      expr->type,
      integer2binary(
        to_constant_int2t(bits).value,
        type_byte_size_bits(expr->type).to_uint64()));
    if (!is_nil_expr(value))
      return value;
    break;
  }

  case expr2t::typecast_id:
  {
    const expr2tc &from = to_typecast2t(expr).from;
    if (!is_pointer_type(expr) || is_pointer_type(from))
      break;
    const expr2tc address = value_of(typecast2tc(ptraddr_type2(), from));
    if (is_constant_int2t(address))
      return pointer_at_address(expr->type, to_constant_int2t(address).value);
    break;
  }

  case expr2t::if_id:
  {
    const if2t &i = to_if2t(expr);
    const expr2tc cond = value_of(i.cond);
    if (is_constant_bool2t(cond))
      return value_of(
        to_constant_bool2t(cond).value ? i.true_value : i.false_value);
    break;
  }

  default:;
  }

  expr2tc res = operand_values(expr);
  simplify(res);
  return res;
}

/* Inverts the layout convert_bitcast() reads a type out of a bit-vector with;
 * nil for a type it does not cover. */
expr2tc
smt_solver_baset::value_from_bits(const type2tc &type, const std::string &bits)
{
  const unsigned total = bits.size();
  auto part = [&](const type2tc &t, unsigned offset) {
    const unsigned w = type_byte_size_bits(t).to_uint64();
    if (!w)
      return gen_zero(t);
    return value_from_bits(
      t, bits.substr(total - flattened_position(offset, w, total) - w, w));
  };

  std::vector<expr2tc> parts;
  switch (type->type_id)
  {
  case type2t::pointer_id:
    return pointer_at_address(type, binary2integer(bits, false));

  case type2t::struct_id:
  {
    const struct_type2t &s = to_struct_type(type);
    for (size_t i = 0; i < s.members.size(); i++)
      parts.push_back(part(
        s.members[i], member_offset_bits(type, s.member_names[i]).to_uint64()));
    break;
  }

  case type2t::union_id:
    // As get_by_ast() reads a union: every member, from the same bits.
    for (const type2tc &member : to_union_type(type).members)
      parts.push_back(part(member, 0));
    break;

  case type2t::array_id:
  {
    const array_type2t &a = to_array_type(type);
    if (!is_constant_int2t(a.array_size))
      return expr2tc();
    const unsigned w = type_byte_size_bits(a.subtype).to_uint64();
    for (uint64_t i = 0; i < to_constant_int2t(a.array_size).value.to_uint64();
         i++)
      parts.push_back(part(a.subtype, i * w));
    break;
  }

  case type2t::signedbv_id:
    return constant_int2tc(type, binary2integer(bits, true));

  case type2t::bool_id:
  case type2t::unsignedbv_id:
  case type2t::fixedbv_id:
  case type2t::floatbv_id:
    return get_by_value(type, binary2integer(bits, false));

  default:
    return expr2tc();
  }

  for (const expr2tc &p : parts)
    if (is_nil_expr(p))
      return expr2tc();
  if (is_struct_type(type))
    return constant_struct2tc(type, parts);
  if (is_union_type(type))
    return constant_union2tc(type, "", parts);
  return constant_array2tc(type, parts);
}

/* What convert_typecast_to_ptr() makes of @p address, in the model: the
 * registered object whose range holds it, INVALID where none does. */
expr2tc
smt_solver_baset::pointer_at_address(const type2tc &type, const BigInt &address)
{
  const type2tc int_type = ptraddr_type2();
  auto bound = [&](const char *which, unsigned id) {
    expr2tc v = get_by_type(
      symbol2tc(int_type, fmt::format("__ESBMC_ptr_obj_{}_{}", which, id)));
    return is_constant_int2t(v) ? to_constant_int2t(v).value : BigInt(-1);
  };

  const pointer_logict &logic = pointer_logic.back();
  const unsigned invalid = logic.get_invalid_object();
  for (const auto &[id, _] : addr_space_data.back())
  {
    const BigInt start = bound("start", id);
    if (id != invalid && start <= address && address <= bound("end", id))
      return logic.pointer_expr(
        pointer_logict::pointert(id, address - start), type);
  }
  return logic.pointer_expr(
    pointer_logict::pointert(invalid, address - bound("start", invalid)), type);
}

expr2tc smt_solver_baset::get_by_type(const expr2tc &expr)
{
  model_readt reading(reading_model, expr);
  if (!has_term(expr))
    return value_of(expr);

  switch (expr->type->type_id)
  {
  case type2t::bool_id:
  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
  case type2t::fixedbv_id:
  case type2t::floatbv_id:
  case type2t::union_id:
  case type2t::vector_id:
    return get_by_ast(expr->type, convert_ast(expr));

  case type2t::array_id:
    return get_array(expr);

  case type2t::complex_id:
  case type2t::struct_id:
  case type2t::pointer_id:
    return tuple_api->tuple_get(expr);

  default:
    if (!options.get_bool_option("non-supported-models-as-zero"))
    {
      log_error(
        "Unimplemented type'd expression ({}) in smt get",
        fmt::underlying(expr->type->type_id));
      abort();
    }
    else if (!is_code_type(expr))
    {
      log_warning(
        "Unimplemented type'd expression ({}) in smt get. Returning zero!",
        fmt::underlying(expr->type->type_id));
      return gen_zero(expr->type);
    }
    else
    {
      log_warning(
        "Unimplemented type'd expression ({}) in smt get. Returning nil!",
        fmt::underlying(expr->type->type_id));
      return expr2tc();
    }
  }
}

/* Arrays longer than this are read as if their size were unknown: each element
 * read costs a few KB, and a VLA can declare 2^63 of them. */
static constexpr uint64_t max_model_array_elements = 1ULL << 16;

expr2tc smt_solver_baset::get_array(const type2tc &type, smt_astt array)
{
  // XXX -- printing multidimensional arrays?

  // Fetch the array bounds, if it's huge then assume this is a 1024 element
  // array. Then fetch all elements and formulate a constant_array.
  size_t w = array->sort->get_domain_width();
  if (w > 10)
    w = 10;

  const type2tc flat_type = flatten_array_type(type);
  array_type2t ar = to_array_type(flat_type);

  expr2tc arr_size;
  if (
    type == flat_type && !ar.size_is_infinite &&
    !(is_constant_int2t(ar.array_size) &&
      to_constant_int2t(ar.array_size).value > max_model_array_elements))
    // avoid handelling the flattend multidimensional and malloc arrays(assume
    // size is infinite)
    arr_size = ar.array_size;
  else
    arr_size = constant_int2tc(index_type2(), BigInt(1ULL << w));

  type2tc arr_type = array_type2tc(ar.subtype, arr_size, false);
  std::vector<expr2tc> fields;

  bool uses_tuple_api = is_tuple_array_ast_type(type);

  BigInt elem_size;
  if (is_constant_int2t(arr_size))
  {
    elem_size = to_constant_int2t(arr_size).value;
    assert(elem_size.is_uint64());
  }
  else
    elem_size = BigInt(1ULL << w);

  for (size_t i = 0; i < elem_size; i++)
  {
    expr2tc elem;
    if (uses_tuple_api)
      elem =
        tuple_api->tuple_get_array_elem(array, i, to_array_type(type).subtype);
    else
      elem = array_api->get_array_elem(array, i, ar.subtype);
    fields.push_back(elem);
  }

  return constant_array2tc(arr_type, fields);
}

expr2tc smt_solver_baset::get_array(const expr2tc &expr)
{
  smt_astt array = convert_ast(expr);
  return get_array(expr->type, array);
}

smt_astt smt_solver_baset::array_create(const expr2tc &expr)
{
  if (is_constant_array_of2t(expr))
    return convert_array_of_prep(expr);

  if (
    is_constant_array2t(expr) &&
    is_array_type(to_array_type(expr->type).subtype))
  {
    // Store each element at its padded position; no in-bounds index reads
    // the padding, so it stays unconstrained
    smt_astt ast = convert_ast(symbol2tc(
      flatten_array_type(expr->type), mk_fresh_name("array_create::") + "."));
    std::function<void(const expr2tc &, uint64_t)> store =
      [&](const expr2tc &e, uint64_t base) {
        const array_type2t &t = to_array_type(e->type);
        const uint64_t n = to_constant_int2t(t.array_size).value.to_uint64();
        const uint64_t stride =
          to_constant_int2t(row_stride(t.subtype)).value.to_uint64();
        for (uint64_t i = 0; i < n; i++)
        {
          expr2tc elem = constant_index_into_array(e, i);
          if (is_array_type(t.subtype))
            store(elem, base + (i * stride));
          else
          {
            if (
              is_bool_type(elem->type) && !int_encoding &&
              !array_api->supports_bools_in_arrays)
              elem = typecast2tc(unsignedbv_type2tc(1), elem);
            ast = ast->update(this, ir_ieee_api->stored(elem), base + i);
          }
        }
      };
    store(expr, 0);
    return ast;
  }
  // Check size
  assert(is_constant_array2t(expr) || is_constant_vector2t(expr));
  expr2tc size = array_or_vector_size(expr->type);
  bool is_infinite = array_or_vector_size_is_infinite(expr->type);
  const auto &members = is_constant_array2t(expr)
                          ? to_constant_array2t(expr).datatype_members
                          : to_constant_vector2t(expr).datatype_members;

  // Handle constant array expressions: these don't have tuple type and so
  // don't need funky handling, but we need to create a fresh new symbol and
  // repeatedly store the desired data into it, to create an SMT array
  // representing the expression we're converting.
  std::string name = mk_fresh_name("array_create::") + ".";
  expr2tc newsym = symbol2tc(expr->type, name);

  // Guarentee nothing, this is modelling only.
  if (is_infinite)
    return convert_ast(newsym);

  if (!is_constant_int2t(size))
  {
    log_error("Non-constant sized array of type constant_array_of2t");
    abort();
  }

  const constant_int2t &thesize = to_constant_int2t(size);
  unsigned int sz = thesize.value.to_uint64();

  // Repeatedly store things into this.
  smt_astt newsym_ast = convert_ast(newsym);
  for (unsigned int i = 0; i < sz; i++)
  {
    expr2tc init = members[i];

    // Workaround for bools-in-arrays
    if (
      is_bool_type(members[i]->type) && !int_encoding &&
      !array_api->supports_bools_in_arrays)
      init = typecast2tc(unsignedbv_type2tc(1), init);

    newsym_ast = newsym_ast->update(this, ir_ieee_api->stored(init), i);
  }

  return newsym_ast;
}

smt_astt smt_solver_baset::convert_array_of_prep(const expr2tc &expr)
{
  const constant_array_of2t &arrof = to_constant_array_of2t(expr);
  const array_type2t &arrtype = to_array_type(arrof.type);
  expr2tc base_init;
  unsigned long array_size = 0;

  // Nested infinite arrays (e.g. Solidity nested mappings): do NOT flatten.
  // Create Array(BV64, Array(BV64, V)) where the inner initializer is itself
  // an array_of that will be recursively converted.
  if (arrtype.size_is_infinite && is_array_type(arrtype.subtype))
  {
    // Convert the inner array_of initializer directly (recursive)
    smt_astt inner = convert_ast(arrof.initializer);
    array_size = array_domain_width_or_word_size(arrtype);
    return array_api->convert_array_of(inner, array_size);
  }

  // So: we have an array_of, that we have to convert into a bunch of stores.
  // However, it might be a nested array. If that's the case, then we're
  // guaranteed to have another array_of in the initializer which we can flatten
  // to a single array of whatever's at the bottom of the array_of. Or, it's
  // a constant_array, in which case we can just copy the contents.
  if (is_array_type(arrtype.subtype))
  {
    expr2tc rec_expr = expr;

    if (is_constant_array_of2t(to_constant_array_of2t(rec_expr).initializer))
    {
      type2tc flat_type = flatten_array_type(expr->type);
      const array_type2t &arrtype2 = to_array_type(flat_type);
      array_size = array_domain_width_or_word_size(arrtype2);

      while (is_constant_array_of2t(rec_expr))
        rec_expr = to_constant_array_of2t(rec_expr).initializer;

      base_init = rec_expr;
    }
    else
    {
      // Repeat the row, and let the constant-array path lay it out
      assert(
        is_constant_int2t(arrtype.array_size) &&
        "Cannot have complex nondet-sized array_of initializers");
      const uint64_t size =
        to_constant_int2t(arrtype.array_size).value.to_uint64();
      return convert_ast(constant_array2tc(
        arrof.type,
        std::vector<expr2tc>(
          size, to_constant_array_of2t(rec_expr).initializer)));
    }
  }
  else
  {
    base_init = arrof.initializer;
    array_size = array_domain_width_or_word_size(arrtype);
  }

  if (is_struct_type(base_init->type))
    return tuple_api->tuple_array_of(base_init, array_size);
  if (is_pointer_type(base_init->type))
    return pointer_array_of(base_init, array_size);
  else
    return array_api->convert_array_of(
      ir_ieee_api->stored(base_init), array_size);
}

smt_astt array_iface::default_convert_array_of(
  smt_astt init_val,
  unsigned long array_size,
  smt_solver_baset *ctx)
{
  // We now an initializer, and a size of array to build. So:
  // Repeatedly store things into this.
  // XXX int mode

  if (init_val->sort->id == SMT_SORT_BOOL && !supports_bools_in_arrays)
  {
    smt_astt zero = ctx->mk_smt_bv(BigInt(0), 1);
    smt_astt one = ctx->mk_smt_bv(BigInt(0), 1);
    init_val = ctx->mk_ite(init_val, one, zero);
  }

  smt_sortt domwidth = ctx->mk_int_bv_sort(array_size);
  smt_sortt arrsort = ctx->mk_array_sort(domwidth, init_val->sort);
  smt_astt newsym_ast =
    ctx->mk_fresh(arrsort, "default_array_of::", init_val->sort);

  unsigned long long sz = 1ULL << array_size;
  for (unsigned long long i = 0; i < sz; i++)
    newsym_ast = newsym_ast->update(ctx, init_val, i);

  return newsym_ast;
}

smt_astt smt_solver_baset::pointer_array_of(
  const expr2tc &init_val [[maybe_unused]],
  unsigned long array_width)
{
  // Actually a tuple, but the operand is going to be a symbol, null.
  assert(
    is_symbol2t(init_val) &&
    "Pointer type'd array_of can only be an "
    "array of null");

#ifndef NDEBUG
  const symbol2t &sym = to_symbol2t(init_val);
  assert(
    sym.thename == "NULL" &&
    "Pointer type'd array_of can only be an "
    "array of null");
#endif

  // Well known value; zero and zero.
  expr2tc zero_val = constant_int2tc(machine_ptr, BigInt(0));
  std::vector<expr2tc> operands;
  operands.reserve(2);
  operands.push_back(zero_val);
  operands.push_back(zero_val);

  expr2tc strct = constant_struct2tc(pointer_struct, std::move(operands));
  return tuple_api->tuple_array_of(strct, array_width);
}

smt_astt smt_solver_baset::tuple_array_create_despatch(
  const expr2tc &expr,
  smt_sortt domain)
{
  // Take a constant_array2t or an array_of, and format the data from them into
  // a form palatable to tuple_array_create.

  // Strip out any pointers
  type2tc arr_type = expr->type;
  rewrite_ptrs_to_structs(arr_type);

  if (is_constant_array_of2t(expr))
  {
    const constant_array_of2t &arr = to_constant_array_of2t(expr);
    smt_astt arg = convert_ast(arr.initializer);

    return tuple_api->tuple_array_create(arr_type, &arg, true, domain);
  }

  assert(is_constant_array2t(expr));
  const constant_array2t &arr = to_constant_array2t(expr);
  std::vector<smt_astt> args(arr.datatype_members.size());
  unsigned int i = 0;
  for (auto const &it : arr.datatype_members)
  {
    args[i] = convert_ast(it);
    i++;
  }

  return tuple_api->tuple_array_create(arr_type, args.data(), false, domain);
}

void smt_solver_baset::rewrite_ptrs_to_structs(type2tc &type)
{
  // Type may contain pointers; replace those with the structure equivalent.
  // Ideally the real solver will never see pointer types.
  // Create a delegate that recurses over all subtypes, replacing pointers
  // as we go.
  struct
  {
    const type2tc &pointer_struct;

    void operator()(type2tc &e) const
    {
      if (is_pointer_type(e))
      {
        // Replace this field of the expr with a pointer struct :O:O:O:O
        e = pointer_struct;
      }
      else
      {
        // Recurse
        e->Foreach_subtype(*this);
      }
    }
  } delegate = {pointer_struct};

  type->Foreach_subtype(delegate);
}

// Default behaviors for SMT AST's

void smt_ast::assign(smt_solver_baset *ctx, smt_astt sym) const
{
  ctx->assert_ast(eq(ctx, sym));
}

smt_astt
smt_ast::ite(smt_solver_baset *ctx, smt_astt cond, smt_astt falseop) const
{
  return ctx->mk_ite(cond, this, falseop);
}

smt_astt smt_ast::with_sort(smt_solver_baset *, smt_sortt s) const
{
  const_cast<smt_ast *>(this)->sort = s;
  return this;
}

smt_astt smt_ast::eq(smt_solver_baset *ctx, smt_astt other) const
{
  // Simple approach: this is a leaf piece of SMT, compute a basic equality.
  return ctx->mk_eq(this, other);
}

smt_astt smt_ast::update(
  smt_solver_baset *ctx,
  smt_astt value,
  unsigned int idx,
  const expr2tc &idx_expr) const
{
  // If we're having an update applied to us, then the only valid situation
  // this can occur in is if we're an array.
  assert(sort->id == SMT_SORT_ARRAY);

  // We're an array; just generate a 'with' operation.
  expr2tc index;
  if (is_nil_expr(idx_expr))
  {
    size_t dom_width =
      ctx->int_encoding ? config.ansi_c.int_width : sort->get_domain_width();
    index = constant_int2tc(unsignedbv_type2tc(dom_width), BigInt(idx));
  }
  else
  {
    index = idx_expr;
  }

  return ctx->mk_store(this, ctx->convert_ast(index), value);
}

smt_astt smt_ast::select(smt_solver_baset *ctx, const expr2tc &idx) const
{
  assert(
    sort->id == SMT_SORT_ARRAY &&
    "Select operation applied to non-array scalar AST");

  smt_astt args[2];
  args[0] = this;
  args[1] = ctx->convert_ast(idx);
  return ctx->mk_select(args[0], args[1]);
}

smt_astt
smt_ast::element_in_model(smt_solver_baset *ctx, const expr2tc &index) const
{
  return select(ctx, index);
}

smt_astt smt_ast::project(
  smt_solver_baset *ctx [[maybe_unused]],
  unsigned int idx [[maybe_unused]]) const
{
  log_error("Projecting from non-tuple based AST");
  abort();
}

std::string smt_solver_baset::dump_smt()
{
  log_error("SMT dump not implemented for {}", solver_text());
  abort();
}

void smt_solver_baset::print_model()
{
  log_error("SMT model printing not implemented for {}", solver_text());
  abort();
}

tvt smt_solver_baset::l_get(smt_astt a)
{
  // Memoise against the current model. The cache is cleared whenever the
  // model can change (pre_solve / push_ctx / pop_ctx), so a hit always
  // reflects the assignment produced by the most recent solve. Guard ASTs
  // recur across thousands of SSA steps during trace building and each
  // miss bottoms out in an O(formula) get_bool(), so this collapses
  // repeated queries to one solver call per distinct AST.
  auto it = l_get_cache.find(a);
  if (it != l_get_cache.end())
    return it->second;
  tvt res = get_bool(a);
  l_get_cache.emplace(a, res);
  return res;
}

tvt smt_solver_baset::l_get(const expr2tc &expr)
{
  assert(is_bool_type(expr));
  model_readt reading(reading_model, expr);
  if (has_term(expr))
    return l_get(convert_ast(expr));

  expr2tc value = value_of(expr);
  if (is_nil_expr(value) || !is_constant_bool2t(value))
    return tvt(tvt::TV_UNKNOWN);
  return tvt(to_constant_bool2t(value).value);
}

void smt_solver_baset::dump_expr(const expr2tc &expr)
{
  convert_ast(expr)->dump();
}

expr2tc smt_solver_baset::get_by_ast(const expr2tc &expr)
{
  model_readt reading(reading_model, expr);
  if (!has_term(expr))
    return value_of(expr);
  return get_by_ast(expr->type, convert_ast(expr));
}

expr2tc smt_solver_baset::get_by_value(const type2tc &type, BigInt value)
{
  switch (type->type_id)
  {
  case type2t::bool_id:
    return value.is_zero() ? gen_false_expr() : gen_true_expr();

  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
    return constant_int2tc(type, value);

  case type2t::fixedbv_id:
  {
    // Build the fixedbv from its spec + raw bit pattern directly, mirroring
    // fixedbvt::from_expr (spec from the type, v = the value's signed binary
    // round-trip) without staging a legacy constant_exprt / type
    // back-migration.
    fixedbvt fbv(fixedbv_spect(to_fixedbv_type(type)));
    fbv.set_value(
      binary2integer(integer2binary(value, type->get_width()), true));
    return constant_fixedbv2tc(fbv);
  }

  case type2t::floatbv_id:
  {
    // Likewise mirror ieee_floatt::from_expr: spec from the type, then unpack
    // the raw IEEE bit pattern (the value's unsigned binary round-trip).
    ieee_floatt f(ieee_float_spect(to_floatbv_type(type)));
    f.unpack(binary2integer(integer2binary(value, type->get_width()), false));
    return constant_floatbv2tc(f);
  }

  default:;
  }

  if (options.get_bool_option("non-supported-models-as-zero"))
  {
    log_warning(
      "Can't generate one for type {}. Returning zero", get_type_id(type));
    return gen_zero(type);
  }

  log_error("Can't generate one for type {}", get_type_id(type));
  abort();
}

smt_sortt smt_solver_baset::mk_bool_sort()
{
  log_error("Chosen solver doesn't support boolean sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_real_sort()
{
  log_error("Chosen solver doesn't support real sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_int_sort()
{
  log_error("Chosen solver doesn't support integer sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_bv_sort(std::size_t)
{
  log_error("Chosen solver doesn't support bit vector sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_fbv_sort(std::size_t)
{
  log_error("Chosen solver doesn't support bit vector sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_array_sort(smt_sortt, smt_sortt)
{
  log_error("Chosen solver doesn't support array sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_bvfp_sort(std::size_t, std::size_t)
{
  log_error("Chosen solver doesn't support bit vector sorts");
  abort();
}

smt_sortt smt_solver_baset::mk_bvfp_rm_sort()
{
  log_error("Chosen solver doesn't support bit vector sorts");
  abort();
}

smt_astt smt_solver_baset::mk_bvredor(smt_astt op)
{
  // bvredor = bvnot(bvcomp(x,0)) ? bv1 : bv0;

  smt_astt comp = mk_eq(op, mk_smt_bv(BigInt(0), op->sort->get_data_width()));

  smt_astt ncomp = mk_not(comp);

  // If it's true, return 1. Return 0, othewise.
  return mk_ite(ncomp, mk_smt_bv(1, 1), mk_smt_bv(BigInt(0), 1));
}

smt_astt smt_solver_baset::mk_bvredand(smt_astt op)
{
  // bvredand = bvcomp(x,-1) ? bv1 : bv0;

  smt_astt comp =
    mk_eq(op, mk_smt_bv(BigInt(ULLONG_MAX), op->sort->get_data_width()));

  // If it's true, return 1. Return 0, othewise.
  return mk_ite(comp, mk_smt_bv(1, 1), mk_smt_bv(BigInt(0), 1));
}

smt_astt smt_solver_baset::mk_add(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvadd(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_sub(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvsub(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_mul(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvmul(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_mod(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvsmod(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvumod(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_div(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvsdiv(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvudiv(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_shl(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvshl(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvashr(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvlshr(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_neg(smt_astt a)
{
  (void)a;
  abort();
}

smt_astt smt_solver_baset::mk_bvneg(smt_astt a)
{
  (void)a;
  abort();
}

smt_astt smt_solver_baset::mk_bvnot(smt_astt a)
{
  (void)a;
  abort();
}

smt_astt smt_solver_baset::convert_bitnot(smt_astt a)
{
  // Over unbounded integers ~x is exactly -x - 1.
  if (int_encoding)
    return mk_sub(mk_neg(a), mk_smt_int(BigInt(1)));
  return mk_bvnot(a);
}

smt_astt smt_solver_baset::mk_bvxor(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvor(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvand(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_implies(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_xor(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_or(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_and(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_not(smt_astt a)
{
  (void)a;
  abort();
}

smt_astt smt_solver_baset::mk_lt(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvult(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvslt(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_gt(smt_astt a, smt_astt b)
{
  assert(a->sort->id == SMT_SORT_INT || a->sort->id == SMT_SORT_REAL);
  assert(b->sort->id == SMT_SORT_INT || b->sort->id == SMT_SORT_REAL);
  return mk_lt(b, a);
}

smt_astt smt_solver_baset::mk_bvugt(smt_astt a, smt_astt b)
{
  assert(a->sort->id != SMT_SORT_INT && a->sort->id != SMT_SORT_REAL);
  assert(b->sort->id != SMT_SORT_INT && b->sort->id != SMT_SORT_REAL);
  assert(a->sort->get_data_width() == b->sort->get_data_width());
  return mk_not(mk_bvule(a, b));
}

smt_astt smt_solver_baset::mk_bvsgt(smt_astt a, smt_astt b)
{
  assert(a->sort->id != SMT_SORT_INT && a->sort->id != SMT_SORT_REAL);
  assert(b->sort->id != SMT_SORT_INT && b->sort->id != SMT_SORT_REAL);
  assert(a->sort->get_data_width() == b->sort->get_data_width());
  return mk_not(mk_bvsle(a, b));
}

smt_astt smt_solver_baset::mk_le(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvule(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_bvsle(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_ge(smt_astt a, smt_astt b)
{
  assert(a->sort->id == SMT_SORT_INT || a->sort->id == SMT_SORT_REAL);
  assert(b->sort->id == SMT_SORT_INT || b->sort->id == SMT_SORT_REAL);
  return mk_le(b, a);
}

smt_astt smt_solver_baset::mk_bvuge(smt_astt a, smt_astt b)
{
  assert(a->sort->id != SMT_SORT_INT && a->sort->id != SMT_SORT_REAL);
  assert(b->sort->id != SMT_SORT_INT && b->sort->id != SMT_SORT_REAL);
  assert(a->sort->get_data_width() == b->sort->get_data_width());
  return mk_not(mk_bvult(a, b));
}

smt_astt smt_solver_baset::mk_bvsge(smt_astt a, smt_astt b)
{
  assert(a->sort->id != SMT_SORT_INT && a->sort->id != SMT_SORT_REAL);
  assert(b->sort->id != SMT_SORT_INT && b->sort->id != SMT_SORT_REAL);
  assert(a->sort->get_data_width() == b->sort->get_data_width());
  return mk_not(mk_bvslt(a, b));
}

smt_astt smt_solver_baset::mk_eq(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_neq(smt_astt a, smt_astt b)
{
  return mk_not(mk_eq(a, b));
}

smt_astt smt_solver_baset::mk_smt_uninterpreted_function(
  const std::string &name,
  const std::vector<smt_astt> &args,
  smt_sortt rangesort)
{
  // Fallback for backends without native uninterpreted-function support: mint a
  // fresh result and Ackermannise functional congruence against every earlier
  // application of the same function. This asserts only a valid property of any
  // function (equal arguments imply an equal result), so it prunes no
  // behaviour. Solvers that expose UFs override this and never reach here.
  smt_astt result = mk_smt_symbol(
    "__esbmc_uf_ackermann::" + name + "$" +
      std::to_string(uf_ackermann_counter++),
    rangesort);

  auto &history = uf_ackermann_history[name];
  for (const auto &prev : history)
  {
    // Only relate applications of equal arity; a different arity cannot be the
    // same function signature. Argument sorts are assumed consistent across
    // applications of one name (a single C declaration), as is required for the
    // native path too.
    if (prev.args.size() != args.size())
      continue;

    // Build (a0 == p0) && (a1 == p1) && ...; an empty argument list leaves the
    // guard tautological, so two nullary applications are simply made equal.
    smt_astt args_equal = mk_smt_bool(true);
    for (std::size_t i = 0; i < args.size(); ++i)
      args_equal = mk_and(args_equal, mk_eq(args[i], prev.args[i]));

    assert_ast(mk_implies(args_equal, mk_eq(result, prev.result)));
  }

  history.push_back({args, result, ctx_level});
  return result;
}

smt_astt smt_solver_baset::mk_store(smt_astt a, smt_astt b, smt_astt c)
{
  (void)a;
  (void)b;
  (void)c;
  abort();
}

smt_astt smt_solver_baset::mk_select(smt_astt a, smt_astt b)
{
  (void)a;
  (void)b;
  abort();
}

smt_astt smt_solver_baset::mk_real2int(smt_astt a)
{
  (void)a;
  abort();
}

smt_astt smt_solver_baset::mk_int2real(smt_astt a)
{
  (void)a;
  abort();
}

smt_astt smt_solver_baset::mk_isint(smt_astt a)
{
  (void)a;
  abort();
}
