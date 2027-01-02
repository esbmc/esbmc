#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/python-list/python_list.h>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/expr/expr_util.h>
#include <util/lang/c_types.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/lang/python_types.h>
#include <algorithm>

using namespace python_expr;

tuple_handler::tuple_handler(
  python_converter &converter,
  type_handler &type_handler)
  : converter_(converter), type_handler_(type_handler)
{
}

std::string
tuple_handler::build_tuple_tag(const std::vector<typet> &element_types) const
{
  std::string tag_name = "tag-tuple";
  for (const auto &type : element_types)
  {
    tag_name += "_" + type.to_string();
  }
  return tag_name;
}

struct_typet tuple_handler::create_tuple_struct_type(
  const std::vector<typet> &element_types) const
{
  struct_typet tuple_type;

  // Add components for each element
  for (size_t i = 0; i < element_types.size(); i++)
  {
    std::string comp_name = "element_" + std::to_string(i);
    struct_typet::componentt comp(comp_name, comp_name, element_types[i]);
    tuple_type.components().push_back(comp);
  }

  // Set the tag to ensure type identity
  tuple_type.tag(build_tuple_tag(element_types));
  set_python_aggregate_kind(tuple_type, "tuple");

  return tuple_type;
}

/* Widen a string element to char[tuple_str_member_size], NUL-padded. Tuple
 * types built from annotations (tuple[str, ...]) cannot know each literal's
 * length, so construction and annotation must agree on one static member
 * width for the sorts to match (#5571). Padding keeps members plain byte
 * values, so every content-based path (struct equality, dict-key lookup,
 * list contains/count/index) works exactly as it does for unpadded strings;
 * a pointer representation instead would make those byte comparisons
 * reinterpret pointer bits, which the memory model does not support. */
exprt tuple_handler::pad_string_element(const exprt &elem) const
{
  const typet padded_type =
    type_handler_.get_typet("str", tuple_str_member_size);
  if (elem.type() == padded_type)
    return elem;

  size_t n = 1; // a bare char is a 1-character string
  if (elem.type().is_array())
  {
    const exprt &size = to_array_type(elem.type()).size();
    if (!size.is_constant())
      return elem; // dynamically-sized: leave unchanged
    n =
      binary2integer(to_constant_expr(size).value().c_str(), false).to_uint64();
  }

  // A longer string keeps its tight width: padding cannot represent it, and
  // truncating would be unsound. Unannotated tuples then behave exactly as
  // before this fix; only reads through a tuple[str, ...] annotation (which
  // assumes the fixed width) remain unsupported for such elements.
  if (n > tuple_str_member_size)
    return elem;

  exprt padded = gen_zero(padded_type);
  for (size_t i = 0; i < n; i++)
  {
    if (!elem.type().is_array())
      padded.operands().at(i) = elem;
    else if (elem.is_constant())
      padded.operands().at(i) = elem.operands().at(i);
    else
      padded.operands().at(i) =
        build_index(elem, from_integer(i, index_type()));
  }
  return padded;
}

exprt tuple_handler::hold_value(
  const nlohmann::json &element,
  const exprt &value,
  code_blockt &block)
{
  const exprt tmp = build_symbol(
    converter_.create_tmp_symbol(element, "$tuple_elem$", value.type(), value));
  const locationt loc = converter_.get_location_from_decl(element);
  code_declt decl(tmp);
  decl.location() = loc;
  block.copy_to_operands(decl);
  code_assignt assign(tmp, converter_.read_stored_str(value));
  assign.location() = loc;
  block.copy_to_operands(assign);
  return tmp;
}

tuple_handler::before_element
tuple_handler::before_converting(const nlohmann::json &element) const
{
  before_element before;
  if (converter_.current_block)
    before.planted_from = converter_.current_block->operands().size();
  if (converter_.contains_named_expr(element))
    before.types = converter_.element_type_registry_;
  return before;
}

void tuple_handler::keep_overwritten_elements(
  const nlohmann::json &element,
  std::vector<exprt> &elems,
  const before_element &before)
{
  if (!converter_.current_block || converter_.in_type_probe())
    return;

  exprt::operandst &planted = converter_.current_block->operands();
  const auto depends_on_calls = [&](const exprt &elem) {
    return converter_.reads_shared_storage(elem) || has_side_effect(elem);
  };
  const auto overwritten = [&](const exprt &elem) {
    const bool shared = depends_on_calls(elem);
    return std::any_of(
      planted.begin() + before.planted_from,
      planted.end(),
      [&](const exprt &code) {
        return python_converter::may_write(code, elem, shared);
      });
  };
  if (std::none_of(elems.begin(), elems.end(), overwritten))
    return;

  code_blockt kept;
  element_type_registry &types = converter_.element_type_registry_;
  for (exprt &elem : elems)
  {
    // A held call may write what an element before it reads.
    if (!depends_on_calls(elem) && !overwritten(elem))
      continue;
    const exprt held =
      hold_value(element, converter_.current_storage(elem, true), kept);
    types.assign_from(
      before.types ? *before.types : types,
      elem.identifier().as_string(),
      held.identifier().as_string());
    elem = held;
  }
  planted.insert(
    planted.begin() + before.planted_from,
    kept.operands().begin(),
    kept.operands().end());
}

exprt tuple_handler::length_as_int(
  const nlohmann::json &node,
  const exprt &value) const
{
  if (!json_utils::is_named_call(node) || node["func"]["id"] != "len")
    return value;
  const exprt length = to_value_expr(value, converter_.name_space());
  return length.type() == size_type()
           ? exprt(typecast_exprt(length, type_handler_.get_typet("int", 0)))
           : length;
}

exprt tuple_handler::get_tuple_expr(const nlohmann::json &element)
{
  assert(element.contains("_type") && element["_type"] == "Tuple");
  assert(element.contains("elts"));

  const nlohmann::json &elts = element["elts"];

  // Process each element and collect expressions
  std::vector<exprt> element_exprs;
  std::vector<typet> element_types;
  element_exprs.reserve(elts.size());
  element_types.reserve(elts.size());

  // A tuple element that is itself a function call (e.g. ``(g(a), g(a))``)
  // comes back from get_expr as a code_function_callt (a code statement).
  // Embedding that directly as a struct operand leaks a call statement into
  // the GOTO RETURN and crashes on a null operand (issue #5036). Normalise it
  // to a value expression and spill it into a temporary, exactly as the list
  // literal path does in python_list::get() for issue #4699.
  auto materialize_tuple_elem = [&](const exprt &raw_elem) -> exprt {
    // A struct member cannot have code type, so a function is stored by its
    // address, as a list element is.
    const exprt elem = decay_function_to_pointer(raw_elem);
    if (elem.is_symbol())
      return elem;

    const exprt value_elem = to_value_expr(elem, converter_.name_space());
    // A discarded type probe must not leave the element evaluated ahead of
    // the guards the real conversion emits.
    if (converter_.in_type_probe())
      return value_elem;

    code_blockt spill;
    const exprt tmp = hold_value(element, value_elem, spill);
    converter_.add_instructions(spill);
    return tmp;
  };

  // First pass: get all expressions to determine types
  for (size_t i = 0; i < elts.size(); i++)
  {
    const before_element before = before_converting(elts[i]);
    // Clear current_lhs so that constructor calls inside tuple elements
    // (e.g. (A(), B())) create their own self temp variable instead of
    // inheriting the outer assignment target as self.
    exprt *saved_lhs = converter_.current_lhs;
    converter_.current_lhs = nullptr;
    exprt elem_expr = converter_.get_expr(elts[i]);
    converter_.current_lhs = saved_lhs;

    // Widen string elements to the fixed tuple member width so the struct
    // sort matches tuple types built from annotations (see
    // pad_string_element). Symbolic char* strings are left as-is.
    if (
      (elem_expr.type().is_array() &&
       type_utils::is_char_storage(elem_expr.type().subtype())) ||
      type_utils::is_char_type(elem_expr.type()))
      elem_expr = pad_string_element(elem_expr);

    elem_expr = materialize_tuple_elem(length_as_int(elts[i], elem_expr));
    keep_overwritten_elements(element, element_exprs, before);
    element_types.push_back(elem_expr.type());
    element_exprs.push_back(elem_expr);
  }

  // Create struct type for the tuple
  struct_typet tuple_type = create_tuple_struct_type(element_types);
  for (size_t i = 0; i < element_exprs.size(); i++)
    converter_.note_tuple_member_list(tuple_type, i, element_exprs[i]);

  exprt tuple_expr = python_expr::build_struct(tuple_type, element_exprs);

  // Set location information
  if (element.contains("lineno"))
    tuple_expr.location() = converter_.get_location_from_decl(element);

  return tuple_expr;
}

bool tuple_handler::is_tuple_type(const type2tc &type)
{
  return is_struct_type(type) &&
         to_struct_type(type).name.as_string().starts_with("tag-tuple");
}

bool tuple_handler::is_tuple_type(const typet &type)
{
  return type.is_struct() && is_tuple_type(migrate_type(type));
}

// Whether @p array is an inline literal holding every member of @p tuple_type.
static bool is_tuple_literal(const exprt &array, const struct_typet &tuple_type)
{
  return array.id() == "struct" &&
         array.operands().size() == tuple_type.components().size();
}

/// The kinds of tuple members that are never equal across kinds; other is a
/// list, an object, None or a member of unknown type.
enum class member_kind
{
  number,
  str,
  tuple,
  other
};

static member_kind kind_of(const typet &t)
{
  if (tuple_handler::is_tuple_type(t))
    return member_kind::tuple;
  if (type_utils::is_string_type(t))
    return member_kind::str;
  return type_utils::is_number_type(python_expr::scalar_probe_type(t))
           ? member_kind::number
           : member_kind::other;
}

/// Whether two tuples of @p type are equal just when their bytes are, as with
/// ints and strs held by value.
static bool bytes_tell_equality(const typet &type)
{
  const auto &members = to_struct_type(type).components();
  return std::all_of(members.begin(), members.end(), [](const auto &member) {
    const typet &t = member.type();
    if (tuple_handler::is_tuple_type(t))
      return bytes_tell_equality(t);
    const type2tc kind = python_expr::scalar_probe_type(t);
    return t.is_array() || is_signedbv_type(kind) || is_unsignedbv_type(kind);
  });
}

tuple_handler::equality
tuple_handler::equality_of(const typet &a, const typet &b)
{
  if (a == b && bytes_tell_equality(a))
    return equality::bytes;
  const auto &ca = to_struct_type(a).components();
  const auto &cb = to_struct_type(b).components();
  if (ca.size() != cb.size())
    return equality::never;

  equality result = equality::members;
  for (size_t i = 0; i < ca.size(); ++i)
  {
    const typet &s = ca[i].type(), &t = cb[i].type();
    const member_kind ks = kind_of(s), kt = kind_of(t);
    equality pair = equality::members;
    if (ks == member_kind::other || kt == member_kind::other)
      pair = equality::bytes;
    else if (ks != kt)
      return equality::never;
    else if (ks == member_kind::tuple)
      pair = s == t ? equality::members : equality_of(s, t);
    if (pair == equality::never)
      return pair;
    if (pair == equality::bytes)
      result = pair;
  }
  return result;
}

exprt tuple_handler::get_tuple_element(
  const exprt &array,
  const struct_typet &tuple_type,
  size_t idx) const
{
  const auto &components = tuple_type.components();

  // An inline tuple literal `(a, b, c)` is a struct_exprt whose operands are
  // already-materialised, addressable temp symbols (see get_tuple_expr). A
  // member access into such a constant struct rvalue is not addressable, so a
  // downstream address_of — e.g. the strcmp set up for a string element —
  // reaches the unhandled constant_struct branch in smt_memspace.cpp and
  // aborts (#5185). Return the operand directly; a named tuple variable is a
  // symbol, for which a member access is a proper lvalue. This mirrors the
  // identical handling in handle_tuple_membership.
  if (is_tuple_literal(array, tuple_type))
    return array.operands()[idx];

  return build_member(
    array, components[idx].get_name(), components[idx].type());
}

expr2tc tuple_handler::get_tuple_element2(
  const exprt &array,
  const struct_typet &tuple_type,
  size_t idx) const
{
  if (is_tuple_literal(array, tuple_type))
    return migrate_expr(array.operands()[idx]);

  const auto &component = tuple_type.components()[idx];
  return python_expr::build_member2(
    array, component.get_name(), component.type());
}

exprt tuple_handler::copy_str_to_member(
  const exprt &str,
  const array_typet &member_type,
  const locationt &loc,
  codet &target_block)
{
  const size_t width =
    binary2integer(to_constant_expr(member_type.size()).value().c_str(), false)
      .to_uint64();
  const typet &char_t = member_type.subtype();
  const exprt nul = gen_zero(char_t);

  symbolt &tmp =
    converter_.create_tmp_symbol(loc, "$tuple_str$", member_type, exprt());
  const exprt dst = build_symbol(tmp);
  code_declt decl(dst);
  decl.location() = loc;
  target_block.copy_to_operands(decl);

  auto src_at = [&](size_t i) {
    return build_index(str, from_integer(i, index_type()), char_t);
  };
  auto dst_at = [&](size_t i) {
    return build_index(dst, from_integer(i, index_type()), char_t);
  };
  // Bytes past the NUL are not read: the source may be a shorter object.
  for (size_t i = 0; i < width; i++)
  {
    const exprt byte =
      i == 0 ? src_at(0)
             : build_if(build_equal(dst_at(i - 1), nul), nul, src_at(i));
    code_assignt store(dst_at(i), byte);
    store.location() = loc;
    target_block.copy_to_operands(store);
  }

  // A member without a NUL holds a str of exactly `width` characters (#5571);
  // a longer one cannot be represented.
  code_assertt fits(build_or(
    build_equal(dst_at(width - 1), nul), build_equal(src_at(width), nul)));
  fits.location() = loc;
  fits.location().comment(
    "str longer than " + std::to_string(width) +
    " characters stored in a tuple[str, ...] value is not supported");
  target_block.copy_to_operands(fits);
  return dst;
}

static std::vector<size_t> non_padding_members(const typet &type)
{
  std::vector<size_t> idx;
  const auto &components = to_struct_type(type).components();
  for (size_t i = 0; i < components.size(); i++)
    if (!components[i].get_is_padding())
      idx.push_back(i);
  return idx;
}

exprt tuple_handler::strip_padding(const exprt &value) const
{
  if (!is_tuple_type(value.type()))
    return value;
  const struct_typet &padded = to_struct_type(value.type());
  const std::vector<size_t> idx = non_padding_members(padded);
  if (idx.size() == padded.components().size())
    return value;

  std::vector<typet> element_types;
  element_types.reserve(idx.size());
  for (size_t i : idx)
    element_types.push_back(padded.components()[i].type());
  const struct_typet tuple_type = create_tuple_struct_type(element_types);
  std::vector<expr2tc> members;
  members.reserve(idx.size());
  for (size_t i : idx)
    members.push_back(get_tuple_element2(value, padded, i));
  return migrate_expr_back(
    constant_struct2tc(migrate_type(tuple_type), members));
}

/// Whether a tuple member of type @p from can be converted to @p to: a str
/// pointer into a fixed-width str member, or one integer width to another.
static bool is_coercible_member(const typet &from, const typet &to)
{
  if (from == to)
    return true;
  if (from.is_pointer() && to.is_array())
    return type_utils::is_char_storage(from.subtype()) &&
           type_utils::is_char_storage(to.subtype()) &&
           to_array_type(to).size().is_constant();
  auto is_int = [](const typet &t) {
    return is_bv_type(python_expr::scalar_probe_type(t));
  };
  return is_int(from) && is_int(to);
}

exprt tuple_handler::coerce_to_tuple_type(
  const exprt &value,
  const typet &target,
  const locationt &loc,
  codet &target_block)
{
  if (
    !is_tuple_type(target) || !is_tuple_type(value.type()) ||
    value.type() == target)
    return value;

  // The target may already carry alignment padding (an Optional payload such
  // as tuple[bool, float]) while the literal does not: match real members.
  const struct_typet &from = to_struct_type(value.type());
  const auto &to_members = to_struct_type(target).components();
  const std::vector<size_t> from_idx = non_padding_members(from);
  const std::vector<size_t> to_idx = non_padding_members(target);
  if (from_idx.size() != to_idx.size())
    return value;
  for (size_t k = 0; k < to_idx.size(); k++)
    if (!is_coercible_member(
          from.components()[from_idx[k]].type(), to_members[to_idx[k]].type()))
      return value;

  std::vector<exprt> members;
  members.reserve(to_members.size());
  for (size_t i = 0, k = 0; i < to_members.size(); i++)
  {
    const typet &to_t = to_members[i].type();
    exprt elem = to_members[i].get_is_padding()
                   ? gen_zero(to_t)
                   : get_tuple_element(value, from, from_idx[k++]);
    if (elem.type() != to_t && to_t.is_array())
      elem = copy_str_to_member(elem, to_array_type(to_t), loc, target_block);
    else if (elem.type() != to_t)
      elem = typecast_exprt(elem, to_t);
    members.push_back(elem);
  }
  return python_expr::build_struct(target, members);
}

void tuple_handler::raise_index_error(
  const nlohmann::json &element,
  const exprt &cond)
{
  // A discarded type probe is followed by the real conversion, which emits
  // the guard in its evaluation context; a hoisted raise there could be caught.
  if (converter_.in_type_probe())
    return;

  codet raise("expression");
  raise.copy_to_operands(converter_.get_exception_handler().gen_exception_raise(
    "IndexError", "tuple index out of range"));
  code_ifthenelset guard;
  guard.cond() = cond;
  guard.then_case() = std::move(raise);
  if (element.contains("lineno"))
    guard.location() = converter_.get_location_from_decl(element);
  converter_.add_instruction(guard);
}

/// The index \p node selects. CPython raises TypeError for one that is not an
/// int, so 0 then stands in for it on the path no execution takes.
exprt tuple_handler::tuple_index(const nlohmann::json &node)
{
  const exprt index = converter_.get_expr(node);
  const std::string kind = converter_.get_python_type_category(index.type());
  const bool is_none = type_utils::is_none_type(index.type());
  const bool is_float =
    is_floatbv_type(python_expr::scalar_probe_type(index.type()));
  // A bool is an int, but its bit is not one that the callers read.
  if (index.is_true() || index.is_false())
    return from_integer(index.is_true() ? 1 : 0, long_long_int_type());
  if (index.type().is_bool())
    return python_expr::build_typecast(index, long_long_int_type());
  if (
    !converter_.can_emit_operand_statement() ||
    (!is_none && !is_float && (kind.empty() || kind == "numeric")))
    return index;
  converter_.emit_guarded_raise(
    true_exprt(),
    "TypeError",
    "tuple indices must be integers or slices, not " +
      (is_none
         ? std::string("NoneType")
         : converter_.get_type_handler().get_python_type_name(index.type())),
    converter_.get_location_from_decl(node));
  return from_integer(0, long_long_int_type());
}

/// A slice of tuple \p element with a bound not known at conversion has no
/// fixed size, so it is converted as tuple(list(t)[slice]), which is a list.
exprt tuple_handler::slice_through_list(
  const nlohmann::json &element,
  const struct_typet::componentst &members,
  const std::string &symbolic_key)
{
  // The tuple is converted again here, so it must be a read without calls.
  // A list slice with a step not known at conversion, and a list of members
  // of different types, are not sound yet.
  const bool same_types = std::all_of(
    members.begin(), members.end(), [&](const struct_typet::componentt &m) {
      return m.type() == members.front().type();
    });
  if (
    symbolic_key == "step" || !same_types ||
    !python_converter::is_pure_read(element["value"]))
    throw std::runtime_error(
      "Tuple slice with non-constant " + symbolic_key + " is not supported");
  auto call = [&](const char *name, nlohmann::json arg) {
    nlohmann::json node = {
      {"_type", "Call"},
      {"func", {{"_type", "Name"}, {"id", name}, {"ctx", {{"_type", "Load"}}}}},
      {"args", nlohmann::json::array({std::move(arg)})},
      {"keywords", nlohmann::json::array()}};
    json_utils::copy_location(element, node);
    json_utils::copy_location(element, node["func"]);
    return node;
  };
  nlohmann::json sub = element;
  sub["value"] = call("list", element["value"]);
  return converter_.get_expr(call("tuple", std::move(sub)));
}

exprt tuple_handler::handle_tuple_subscript(
  const exprt &array,
  const nlohmann::json &slice,
  const nlohmann::json &element)
{
  assert(array.type().is_struct());
  const struct_typet &tuple_type = to_struct_type(array.type());

  // Verify it's a tuple
  if (!is_tuple_type(tuple_type))
  {
    throw std::runtime_error(
      "Subscript on non-tuple struct type: " +
      struct_name_of(tuple_type).as_string());
  }

  // Slicing: t[lower:upper:step]. Build a fresh sub-tuple at compile time.
  if (slice.contains("_type") && slice["_type"] == "Slice")
  {
    const auto &components = tuple_type.components();
    const long long n = static_cast<long long>(components.size());

    std::string symbolic_key;
    auto resolve_const =
      [&](const std::string &key, long long fallback) -> long long {
      if (!slice.contains(key) || slice[key].is_null())
        return fallback;
      const exprt e =
        converter_.once_bound_int(slice[key], converter_.get_expr(slice[key]));
      if (e.is_constant())
        return binary2integer(to_constant_expr(e).value().c_str(), true)
          .to_int64();
      if (
        e.id() == "unary-" && e.operands().size() == 1 &&
        e.operands()[0].is_constant())
        return -binary2integer(
                  to_constant_expr(e.operands()[0]).value().c_str(), true)
                  .to_int64();
      if (symbolic_key.empty())
        symbolic_key = key;
      return fallback;
    };

    long long step = resolve_const("step", 1);
    if (step == 0)
      throw std::runtime_error("slice step cannot be zero");

    long long lower = resolve_const("lower", step > 0 ? 0 : n - 1);
    long long upper = resolve_const("upper", step > 0 ? n : -n - 1);
    if (!symbolic_key.empty())
      return slice_through_list(element, components, symbolic_key);

    // A bound past either end stops at it: [0, n] going forward, [-1, n-1]
    // going backward.
    auto clamp = [n, step](long long v) -> long long {
      if (v < 0)
        v += n;
      return step > 0 ? std::clamp(v, 0LL, n) : std::clamp(v, -1LL, n - 1);
    };

    lower = clamp(lower);
    upper = clamp(upper);

    // Collect the indices that survive the slice.
    std::vector<size_t> kept;
    if (step > 0)
      for (long long i = lower; i < upper; i += step)
        kept.push_back(static_cast<size_t>(i));
    else
      for (long long i = lower; i > upper; i += step)
        kept.push_back(static_cast<size_t>(i));

    // Build the sub-tuple struct.
    std::vector<typet> elem_types;
    elem_types.reserve(kept.size());
    for (size_t k : kept)
      elem_types.push_back(components[k].type());
    struct_typet new_type = create_tuple_struct_type(elem_types);

    // V.3: build the sub-tuple value in IREP2, back-migrating once.
    std::vector<expr2tc> members;
    members.reserve(kept.size());
    for (size_t k : kept)
      members.push_back(get_tuple_element2(array, tuple_type, k));
    exprt result =
      migrate_expr_back(constant_struct2tc(migrate_type(new_type), members));

    if (element.contains("lineno"))
      result.location() = converter_.get_location_from_decl(element);
    return result;
  }

  // Convert subscript to member access
  const exprt index_expr = tuple_index(slice);

  BigInt index_val;

  // Handle both constant and unary minus (negative indices)
  if (index_expr.is_constant())
  {
    const constant_exprt &const_index = to_constant_expr(index_expr);
    index_val = binary2integer(const_index.value().c_str(), false);
  }
  else if (
    index_expr.id() == "unary-" && index_expr.operands().size() == 1 &&
    index_expr.operands()[0].is_constant())
  {
    // Handle negative indices such as -1, -2
    const constant_exprt &const_operand =
      to_constant_expr(index_expr.operands()[0]);
    BigInt positive_val = binary2integer(const_operand.value().c_str(), false);
    index_val = -positive_val;
  }
  else
  {
    // Non-constant index: build an if-expression chain selecting the matching
    // element. Only supported when every tuple component has the same type,
    // since the result must have a single type. An index outside
    // [-N, N) raises IndexError.
    const auto &components = tuple_type.components();
    if (components.empty())
    {
      // Every index is out of range, so the selected value is dead and only
      // the raise carries meaning. Iterating an empty tuple lowers to a
      // subscript under a `0 < 0` guard, which leaves it unreachable.
      raise_index_error(element, true_exprt());
      return gen_zero(int_type());
    }

    const typet &first_type = components.front().type();
    for (const auto &comp : components)
    {
      if (!base_type_eq(comp.type(), first_type, converter_.ns))
        throw std::runtime_error(
          "Tuple subscript with non-constant index requires all elements to "
          "have the same type");
    }

    const size_t n = components.size();
    typet idx_type = index_expr.type();

    // Normalise negative indices: idx_norm = i < 0 ? i + n : i.
    // V.3: built in IREP2 (all operands are idx_type, so the if2t branch
    // types agree). idx2t/idxnorm2 are reused by the bounds check and the
    // select chain below.
    const type2tc idx2t = migrate_type(idx_type);
    expr2tc index2;
    migrate_expr(index_expr, index2);
    const expr2tc n2 = from_integer(BigInt(n), idx2t);
    const expr2tc zero2 = gen_zero(idx2t);
    const expr2tc idxnorm2 = if2tc(
      idx2t, lessthan2tc(index2, zero2), add2tc(idx2t, index2, n2), index2);

    raise_index_error(
      element,
      migrate_expr_back(or2tc(
        lessthan2tc(idxnorm2, zero2), greaterthanequal2tc(idxnorm2, n2))));

    // Build chain: i==n-1 ? element_(n-1) : (... ? ... : element_0)
    // V.3: build the index select chain in IREP2. This path is gated to
    // base_type_eq-homogeneous tuples (checked above), so the if2t branch
    // types normally agree; a defensive exact-type guard keeps any
    // base_type_eq-but-not-identical component on the legacy builder.
    const type2tc ft2 = migrate_type(first_type);
    // idx2t and idxnorm2 are already in scope from the index-norm block above.
    exprt chain = get_tuple_element(array, tuple_type, 0);
    for (size_t k = 1; k < n; ++k)
    {
      exprt member = get_tuple_element(array, tuple_type, k);
      const expr2tc cond2 =
        equality2tc(idxnorm2, from_integer(BigInt(k), idx2t));
      if (member.type() == first_type && chain.type() == first_type)
      {
        expr2tc member2;
        expr2tc chain2;
        migrate_expr(member, member2);
        migrate_expr(chain, chain2);
        chain = migrate_expr_back(if2tc(ft2, cond2, member2, chain2));
      }
      else
      {
        if_exprt sel(migrate_expr_back(cond2), member, chain);
        sel.type() = first_type;
        chain = sel;
      }
    }

    if (element.contains("lineno"))
      chain.location() = converter_.get_location_from_decl(element);

    return chain;
  }

  // Handle negative indices (Python-style: -1 means last element)
  size_t tuple_size = tuple_type.components().size();

  if (index_val < 0)
    index_val += tuple_size;

  // Convert BigInt to size_t for array indexing
  size_t idx = index_val.to_int64();

  // Check bounds
  if (index_val < 0 || idx >= tuple_size)
  {
    throw std::runtime_error(
      "Tuple index out of range (size: " + std::to_string(tuple_size) + ")");
  }

  // Create member access expression: t[0] -> t.element_0 (or, for an inline
  // tuple literal, the addressable operand symbol — see get_tuple_element).
  exprt result = get_tuple_element(array, tuple_type, idx);

  if (element.contains("lineno"))
  {
    locationt loc = converter_.get_location_from_decl(element);
    result.location() = std::move(loc);
  }

  return result;
}

exprt tuple_handler::prepare_rhs_for_unpacking(
  const nlohmann::json &ast_node,
  exprt &rhs,
  codet &target_block)
{
  // If RHS is a function call, we need to create a temporary variable first
  // because we can't do member access on a side effect expression. A call
  // nested in the RHS (`*(T *)xs.pop()->value`) is bound too, or each target
  // would run it again.
  if (rhs.is_function_call() || has_side_effect(rhs))
  {
    locationt loc = converter_.get_location_from_decl(ast_node);
    std::string temp_name =
      "ESBMC_unpack_temp_" +
      std::to_string(reinterpret_cast<uintptr_t>(&ast_node));

    symbol_id temp_sid = converter_.create_symbol_id();
    temp_sid.set_object(temp_name);
    // Both operands of one node may need a temporary (#13324).
    while (converter_.symbol_table().find_symbol(temp_sid.to_string()))
    {
      temp_name += '$';
      temp_sid.set_object(temp_name);
    }

    symbolt temp_symbol = converter_.create_symbol(
      loc.get_file().as_string(),
      temp_name,
      temp_sid.to_string(),
      loc,
      rhs.type());
    temp_symbol.lvalue = true;
    temp_symbol.file_local = true;
    temp_symbol.is_extern = false;
    temp_symbol.static_lifetime = false;

    symbolt *added_temp =
      converter_.symbol_table().move_symbol_to_context(temp_symbol);
    exprt temp_var = build_symbol(*added_temp);
    if (const std::string ret = converter_.returned_list_id(rhs); !ret.empty())
      converter_.get_element_type_registry().assign_from(
        ret, temp_sid.to_string());

    if (rhs.is_function_call())
    {
      code_function_callt &call = static_cast<code_function_callt &>(rhs);
      call.lhs() = temp_var;
      target_block.copy_to_operands(rhs);
      if (
        const symbolt *callee =
          converter_.find_symbol(call.function().identifier().as_string()))
        converter_.call_temp_callees()[temp_sid.to_string()] =
          callee->name.as_string();
    }
    else
    {
      code_assignt temp_assign(temp_var, rhs);
      temp_assign.location() = std::move(loc);
      target_block.copy_to_operands(temp_assign);
    }

    return temp_var;
  }

  return rhs;
}

void tuple_handler::handle_tuple_unpacking(
  const nlohmann::json &ast_node,
  const nlohmann::json &target,
  exprt &rhs,
  codet &target_block)
{
  const struct_typet &tuple_type = to_struct_type(rhs.type());

  // Verify it's a tuple
  if (!is_tuple_type(tuple_type))
  {
    throw std::runtime_error(
      "Cannot unpack non-tuple type: " +
      struct_name_of(tuple_type).as_string());
  }

  const auto &targets = target["elts"];
  const size_t n = tuple_type.components().size();
  const size_t star_idx = starred_target_index(targets);

  if (star_idx == targets.size() && targets.size() != n)
  {
    throw std::runtime_error(
      "Cannot unpack tuple: expected " + std::to_string(targets.size()) +
      " values, got " + std::to_string(n));
  }

  // A tuple's length is static, so a starred target short of values is a
  // ValueError known at conversion time.
  if (n + 1 < targets.size())
  {
    codet raise("expression");
    raise.copy_to_operands(
      converter_.get_exception_handler().gen_exception_raise(
        "ValueError",
        "not enough values to unpack (expected at least " +
          std::to_string(targets.size() - 1) + ", got " + std::to_string(n) +
          ")"));
    raise.location() = converter_.get_location_from_decl(ast_node);
    target_block.copy_to_operands(raise);
    return;
  }

  // Create assignments: x = temp.element_0, y = temp.element_1, ...
  for (size_t t = 0; t < targets.size(); t++)
  {
    if (t == star_idx)
    {
      assign_starred_elements(
        ast_node,
        targets[t]["value"],
        rhs,
        t,
        n + 1 - targets.size(),
        target_block);
      continue;
    }

    // Targets after the starred one take the tuple's trailing elements
    const size_t i = t < star_idx ? t : t + n - targets.size();
    const std::string tgt_type = targets[t]["_type"].get<std::string>();

    // Nested tuple/list target, e.g. `(a, b), c = pair_and_value`. A literal's
    // operand is the element itself, so a list built in place keeps its
    // recorded element types.
    if (tgt_type == "Tuple" || tgt_type == "List")
    {
      converter_.unpack_nested_target(
        ast_node,
        targets[t],
        rhs.id() == "struct" ? rhs.operands()[i]
                             : build_member(
                                 rhs,
                                 "element_" + std::to_string(i),
                                 tuple_type.components()[i].type()),
        target_block);
      continue;
    }

    if (tgt_type != "Name")
    {
      throw std::runtime_error(
        "Tuple unpacking only supports simple names, not " + tgt_type);
    }

    // Create member access: temp.element_i
    std::string member_name = "element_" + std::to_string(i);
    const typet &member_type = tuple_type.components()[i].type();
    exprt member_access = build_member(rhs, member_name, member_type);
    const exprt target = build_symbol(unpack_target_symbol(
      targets[t], unpack_target_type(rhs, member_type), target_block));
    assign_unpacked_element(
      target,
      member_access,
      converter_.get_location_from_decl(ast_node),
      target_block);
    // A list taken out of a tuple literal keeps its element types (#8928),
    // one out of a tuple parameter those its calls pass, and one out of an
    // annotated tuple its annotation's (#10234).
    const exprt source = unpacked_list_source(rhs, i);
    if (source.is_symbol())
      converter_.get_element_type_registry().assign_from(
        source.identifier().as_string(), target.identifier().as_string());
    else if (!converter_.record_param_tuple_member(rhs, i, target))
      converter_.record_annotated_tuple_member(member_access, target);
  }
}

// The list a tuple's element @p i was built from: the literal's own operand,
// or for a tuple variable bound once to a literal and read once, the operand of
// that literal.
exprt tuple_handler::unpacked_list_source(const exprt &rhs, size_t i) const
{
  if (rhs.id() == "struct")
    return rhs.operands()[i];
  if (!rhs.is_symbol() || !converter_.unpack_record_in_force())
    return nil_exprt();
  const symbolt *tuple = converter_.find_symbol(rhs.identifier().as_string());
  if (
    !tuple || tuple->get_value().id() != "struct" ||
    tuple->get_value().operands().size() <= i)
    return nil_exprt();
  return tuple->get_value().operands()[i];
}

// A str element of a tuple held in a list or dict (reached through a
// dereference) outlives the target, so the target can point at it; a later
// rebinding to a call's char* result then keeps the symbol's type (#8667). A
// local tuple, such as a loop variable, can expire first, so it is copied.
typet tuple_handler::unpack_target_type(
  const exprt &rhs,
  const typet &member_type) const
{
  if (member_type.is_array() && rhs.id() == "dereference")
    return pointer_typet(member_type.subtype());
  return member_type;
}

void tuple_handler::assign_unpacked_element(
  const exprt &target,
  const exprt &member_access,
  const locationt &loc,
  codet &target_block)
{
  const typet &member_type = member_access.type();

  // A pointer target shares the element's storage: a str is immutable.
  if (member_type.is_array() && target.type().is_pointer())
  {
    exprt addr = build_address_of(build_index(
      member_access,
      from_integer(0, index_type()),
      to_array_type(member_type).subtype()));
    if (addr.type() != target.type())
      addr = typecast_exprt(addr, target.type());
    code_assignt assign(target, addr);
    assign.location() = loc;
    target_block.copy_to_operands(assign);
    return;
  }

  // A tuple held in a list is reached through a dereference, and the
  // dereference layer refuses to build a whole-array rvalue, as C does. A
  // string element is such an array, so copy it element by element; its size
  // is static, so the two are the same assignment (#7693).
  if (member_type.is_array() && to_array_type(member_type).size().is_constant())
  {
    const array_typet &arr_t = to_array_type(member_type);
    const BigInt n =
      binary2integer(to_constant_expr(arr_t.size()).value().c_str(), false);
    for (BigInt k = 0; k < n; k = k + 1)
    {
      const exprt idx = from_integer(k, index_type());
      code_assignt store(
        build_index(target, idx, arr_t.subtype()),
        build_index(member_access, idx, arr_t.subtype()));
      store.location() = loc;
      target_block.copy_to_operands(store);
    }
    return;
  }

  code_assignt assign(target, member_access);
  assign.location() = loc;
  target_block.copy_to_operands(assign);
}

size_t tuple_handler::starred_target_index(const nlohmann::json &targets) const
{
  size_t i = 0;
  while (i < targets.size() && targets[i]["_type"] != "Starred")
    i++;
  return i;
}

symbolt &tuple_handler::unpack_target_symbol(
  const nlohmann::json &name_node,
  const typet &type,
  codet &target_block)
{
  symbol_id var_sid = converter_.create_symbol_id();
  var_sid.set_object(name_node["id"].get<std::string>());

  if (symbolt *existing = converter_.find_symbol(var_sid.to_string()))
    return *existing;

  locationt loc = converter_.get_location_from_decl(name_node);
  symbolt new_symbol = converter_.create_symbol(
    loc.get_file().as_string(),
    name_node["id"].get<std::string>(),
    var_sid.to_string(),
    loc,
    type);
  new_symbol.lvalue = true;
  new_symbol.file_local = true;
  new_symbol.is_extern = false;
  symbolt &added =
    *converter_.symbol_table().move_symbol_to_context(new_symbol);
  // Without a declaration a local is shared by every frame of a recursive call
  if (!converter_.get_current_func_name().empty())
  {
    code_declt decl(build_symbol(added));
    decl.location() = std::move(loc);
    target_block.copy_to_operands(decl);
  }
  return added;
}

void tuple_handler::assign_starred_elements(
  const nlohmann::json &ast_node,
  const nlohmann::json &star_value,
  const exprt &rhs,
  size_t first,
  size_t count,
  codet &target_block)
{
  if (star_value["_type"] != "Name")
    throw std::runtime_error(
      "Starred unpacking only supports simple names, not " +
      star_value["_type"].get<std::string>());

  const struct_typet &tuple_type = to_struct_type(rhs.type());
  std::vector<exprt> elems;
  for (size_t k = first; k < first + count; k++)
    elems.push_back(build_member(
      rhs, "element_" + std::to_string(k), tuple_type.components()[k].type()));

  // The list's pushes go through add_instruction. Collect them so they land
  // after what target_block already holds, such as the temporary that a
  // call on the right-hand side was stored in.
  code_blockt list_block;
  code_blockt *const saved_block = converter_.current_block;
  converter_.current_block = &list_block;
  const exprt list_expr =
    python_list(converter_, ast_node).build_list_from_exprs(elems);
  converter_.current_block = saved_block;
  for (const exprt &op : list_block.operands())
    target_block.copy_to_operands(op);

  const exprt star = build_symbol(
    unpack_target_symbol(star_value, list_expr.type(), target_block));
  // Retyping a symbol in place would corrupt its earlier uses
  if (star.type() != list_expr.type())
    throw std::runtime_error(
      "Starred unpacking into " + star_value["id"].get<std::string>() +
      ", which already holds a non-list value, is not supported");
  converter_.get_element_type_registry().assign_from(
    list_expr.identifier().as_string(), star.identifier().as_string());

  code_assignt assign(star, list_expr);
  assign.location() = converter_.get_location_from_decl(ast_node);
  target_block.copy_to_operands(assign);
}

/* A str member's length is unknown from a bare 'str' annotation, so use the
 * fixed width get_tuple_expr pads stored strings to; get_typet("str") with
 * no size would yield a degenerate char[0] that can never match a stored
 * value (#5571). The #5444 preprocessor path may stamp a concrete string
 * literal in place of the bare 'str' name (see
 * core_visitors_mixin.py::_size_tuple_str_components) to recover a
 * param-dict tuple[str, ...] key shape across the call boundary; that
 * literal recovers the *structure*, but the member is still sized to the
 * same fixed width so the struct byte layout agrees with the char array
 * get_tuple_expr pads and stores at runtime. bytes members are rejected
 * loudly: bytes values are modelled as int-list objects, and neither
 * get_typet("bytes") (a degenerate int64[0] array) nor the list-pointer
 * type lines up with how tuple construction stores them — reads through
 * such an annotation produce silent false alarms rather than a crash. */
typet tuple_handler::tuple_member_type_from_annotation(
  const nlohmann::json &node)
{
  if (
    node.contains("_type") && node["_type"] == "Constant" &&
    node.contains("value") && node["value"].is_string())
    return type_handler_.get_typet("str", tuple_str_member_size);
  if (node.contains("id") && node["id"].is_string())
  {
    const std::string &id = node["id"].get<std::string>();
    if (id == "str" || id == "string")
      return type_handler_.get_typet("str", tuple_str_member_size);
    if (id == "bytes")
      throw std::runtime_error(
        "tuple[bytes, ...] annotations are not supported");
    // A tuple stores an instance by reference, as get_tuple_expr builds it.
    const typet t = type_handler_.get_typet(id);
    return converter_.is_heap_migrated_class_type(t) ? gen_pointer_type(t) : t;
  }
  // get_typet(json) unwraps list[int] to the bare name `list`, which it
  // then looks up as a variable and types void (#8511).
  if (node.contains("_type") && node["_type"] == "Subscript")
    return converter_.get_type_from_annotation(node, node);
  return type_handler_.get_typet(node);
}

typet tuple_handler::get_tuple_type_from_annotation(
  const nlohmann::json &annotation_node)
{
  assert(
    annotation_node["_type"] == "Subscript" &&
    (annotation_node["value"]["id"] == "tuple" ||
     annotation_node["value"]["id"] == "Tuple"));

  struct_typet tuple_type;
  const auto &slice = annotation_node["slice"];

  // Build tag name matching the pattern used in get_tuple_expr
  std::vector<typet> element_types;

  if (slice.contains("elts"))
  {
    // Multiple element types: tuple[int, str, float]
    for (const auto &elt : slice["elts"])
      element_types.push_back(tuple_member_type_from_annotation(elt));
  }
  else
  {
    // Single element type: tuple[int]. The slice is the lone element node
    // (a bare Name or nested subscript), not an elts list. Without this the
    // tuple would get zero components — the opaque struct the callers of this
    // function are specifically avoiding.
    element_types.push_back(tuple_member_type_from_annotation(slice));
  }

  return create_tuple_struct_type(element_types);
}

// Python's `x in (a, b, c)` is element-wise equality: x == a or x == b or ...
// Strings are compared by content (strcmp), not by pointer/array identity, so
// each string element needs handle_string_comparison rather than
// equality_exprt. An Any variable (void *) holds an int as a pointer, so an
// int or bool element is cast to it, as `v == 1` does.
expr2tc tuple_handler::member_equality(
  const exprt &lhs,
  const exprt &member,
  const nlohmann::json &element)
{
  const bool lhs_is_tuple = is_tuple_type(lhs.type());
  const bool member_is_tuple = is_tuple_type(member.type());
  if (lhs_is_tuple && member_is_tuple)
    return converter_.tuple_equality(lhs, member, element);
  // A None member is a null pointer: strcmp on it would read through it. A
  // None lhs is a pointer, guarded below.
  if (type_utils::is_none_type(member.type()))
  {
    expr2tc none_eq;
    migrate_expr(converter_.handle_none_comparison("Eq", lhs, member), none_eq);
    return none_eq;
  }
  const bool lhs_is_any = python_expr::is_void_pointer(lhs.type());
  const bool lhs_is_string = lhs.type().is_array() || lhs.type().is_pointer();
  const bool comp_is_string =
    member.type().is_array() || member.type().is_pointer();

  expr2tc l2;
  expr2tc m2;
  migrate_expr(lhs, l2);
  migrate_expr(member, m2);
  if (lhs_is_string && comp_is_string)
  {
    // handle_string_comparison folds to a boolean or returns nil, which
    // signals a strcmp(...) == 0 expression assembled like the binop caller.
    exprt l = lhs;
    exprt r = member;
    exprt equality = converter_.handle_string_comparison("Eq", l, r, element);
    expr2tc eq2;
    if (equality.is_nil())
    {
      expr2tc r2;
      migrate_expr(l, eq2);
      migrate_expr(r, r2);
      eq2 = equality2tc(eq2, r2);
    }
    else
      migrate_expr(equality, eq2);
    // A pointer str may hold None, which equals no str.
    if (!lhs.type().is_pointer())
      return eq2;
    return and2tc(notequal2tc(l2, gen_zero(l2->type)), eq2);
  }
  const type2tc member_probe = python_expr::scalar_probe_type(member.type());
  if (lhs_is_any && (is_bv_type(member_probe) || is_bool_type(member_probe)))
    return equality2tc(l2, typecast2tc(l2->type, m2));
  // Cross-type: a string is never == a non-string in Python, nor a tuple == a
  // non-tuple.
  if (lhs_is_string != comp_is_string || lhs_is_tuple != member_is_tuple)
    return gen_false_expr();
  return converter_.member_equal(l2, m2);
}

exprt tuple_handler::handle_tuple_membership(
  const exprt &lhs,
  const exprt &rhs,
  bool invert,
  const nlohmann::json &element)
{
  assert(rhs.type().is_struct());
  const struct_typet &tuple_type = to_struct_type(rhs.type());

  // Verify it's a tuple
  if (!is_tuple_type(tuple_type))
  {
    throw std::runtime_error(
      "Membership test on non-tuple struct type: " +
      struct_name_of(tuple_type).as_string());
  }

  const auto &components = tuple_type.components();
  if (components.empty())
  {
    // Empty tuple: always return false (or true for "not in")
    if (invert)
      return true_exprt();
    else
      return false_exprt();
  }

  // An inline tuple literal `(a, b, c)` is a struct_exprt whose operands are
  // already-materialised, addressable element symbols. A member access into
  // such a constant struct is not addressable, so taking the base address for
  // strcmp would crash; use the operand directly. A named tuple variable is a
  // symbol, for which a member access is a proper lvalue.
  const bool rhs_is_struct_literal =
    rhs.id() == "struct" && rhs.operands().size() == components.size();

  // V.3: build the membership or-fold in IREP2, back-migrated at the return.
  expr2tc result2;
  for (size_t i = 0; i < components.size(); i++)
  {
    exprt member_access =
      rhs_is_struct_literal
        ? rhs.operands()[i]
        : build_member(
            rhs, "element_" + std::to_string(i), components[i].type());
    expr2tc eq2 = member_equality(lhs, member_access, element);
    result2 = (i == 0) ? eq2 : or2tc(result2, eq2);
  }

  return migrate_expr_back(invert ? not2tc(result2) : result2);
}