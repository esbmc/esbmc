#include <numeric>
#include <cassert>
#include <unordered_set>
#include <langapi/language_util.h>
#include <pointer-analysis/value_set.h>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/symtab/context.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/base/prefix.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/expr/type_byte_size.h>

thread_local object_numberingt value_sett::object_numbering;
thread_local std::unordered_set<std::string> value_sett::carried;
thread_local object_number_numberingt value_sett::obj_numbering_refset;

void value_sett::output(std::ostream &out) const
{
  // Iterate over all tracked variables, dumping a list of all the things it
  // might point at.
  for (const auto &value : values)
  {
    std::string identifier, display_name;

    const entryt &e = value.second;

    if (has_prefix(e.identifier, "value_set::dynamic_object"))
    {
      display_name = e.identifier + e.suffix;
      identifier = "";
    }
    else if (e.identifier == "value_set::return_value")
    {
      display_name = "RETURN_VALUE" + e.suffix;
      identifier = "";
    }
    else
    {
      identifier = e.identifier;
      display_name = identifier + e.suffix;
    }

    out << display_name;

    out << " = { ";

    unsigned width = 0;

    for (object_mapt::const_iterator o_it = e.object_map.begin();
         o_it != e.object_map.end();
         ++o_it)
    {
      const expr2tc &o = object_numbering[o_it->first];

      std::string result;

      // Display invalid / unknown objects as just that,
      if (is_invalid2t(o) || is_unknown2t(o))
        result = from_expr(ns, identifier, o);
      else
      {
        // Everything else, display as a tuple of <object, offset, align, type>.
        result = "<" + from_expr(ns, identifier, o) + ", ";

        const objectt &obj = o_it->second;
        if (obj.offset_is_set)
          result += integer2string(obj.offset) + "";
        else
          result += "*";

        result += ", " + std::to_string(obj.offset_alignment);

        result += ", " + from_type(ns, identifier, o->type);

        result += ">";
      }

      // Actually print.
      out << result;

      width += result.size();

      object_mapt::const_iterator next(o_it);
      ++next;

      if (next != e.object_map.end())
      {
        out << ", ";
        if (width >= 40)
          out << "\n      ";
      }
    }

    out << " } "
        << "\n";
  }
}

/// The array member of struct \p obj occupying exactly bytes [begin, end) of
/// it, reached through struct members only; nil if there is none.
static expr2tc array_member_at(expr2tc obj, BigInt begin, BigInt end)
{
  while (is_struct_type(obj))
  {
    const struct_type2t &type = to_struct_type(obj->type);
    expr2tc next;
    for (size_t i = 0; i < type.members.size() && is_nil_expr(next); i++)
    {
      BigInt offset = member_offset(obj->type, type.member_names[i]);
      BigInt size = type_byte_size_default(type.members[i], 0);
      if (offset <= begin && end <= offset + size)
      {
        next = member2tc(type.members[i], obj, type.member_names[i]);
        begin -= offset;
        end -= offset;
      }
    }
    if (is_nil_expr(next))
      return expr2tc();
    if (
      is_array_type(next) && begin.is_zero() &&
      end == type_byte_size(next->type))
      return next;
    obj = next;
  }
  return expr2tc();
}

/// Whether @p to is a pointer, or an integer as wide as one, that reinterprets
/// the bytes of an aggregate @p from.
static bool is_aggregate_address(const type2tc &from, const type2tc &to)
{
  return !is_scalar_type(from) &&
         (is_pointer_type(to) ||
          (is_bv_type(to) && to->get_width() == config.ansi_c.pointer_width()));
}

/// The paths of the members of @p from that can hold an address and start at an
/// offset in [@p first, @p last]. No member starts at a negative offset.
static std::vector<std::string> address_paths(
  const type2tc &from,
  const BigInt &first,
  const BigInt &last,
  const namespacet &ns)
{
  const unsigned width = config.ansi_c.pointer_width();
  std::vector<std::string> paths;
  for (const type2tc &target :
       {pointer_type2tc(get_empty_type()),
        get_uint_type(width),
        get_int_type(width)})
    for (BigInt offset = first; offset <= last; ++offset)
      for (std::string &path :
           member_paths_at_offset(from, offset, target, ns, true))
        paths.push_back(std::move(path));
  return paths;
}

void value_sett::get_cast_value_set(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type,
  bool under_deref) const
{
  // Push straight through casts. A cast pointer may walk the whole object,
  // as a char pointer does, so it no longer stays in an array member.
  const expr2tc &from =
    is_typecast2t(expr) ? to_typecast2t(expr).from : to_bitcast2t(expr).from;
  // Only a cast between integers can still be the offset of an enclosing sum.
  if (!is_bv_type(expr) || !is_bv_type(from))
    under_deref = true;
  object_mapt cast_set;
  const bool from_aggregate = is_aggregate_address(from->type, expr->type);
  std::vector<std::string> paths;
  if (from_aggregate && suffix.empty())
    paths = address_paths(from->type, 0, 0, ns);
  if (paths.empty())
    paths.push_back(suffix);
  // An aggregate read back from a byte buffer is a cast of its stitched bytes
  // to it (#13564): any of its members may hold any address among those bytes.
  if (is_scalar_type(from) && !is_scalar_type(expr))
    paths.push_back("");
  for (const std::string &path : paths)
    get_value_set_rec_cached(from, cast_set, path, original_type, under_deref);
  // The address may also have been stored in pieces, which no member's set
  // records. Unknown keeps a write through this cast from being dropped.
  if (from_aggregate)
    insert(cast_set, unknown2tc(original_type), BigInt(0));
  for (const auto &[n, object] : cast_set)
  {
    objectt o = object;
    o.member_begin = o.member_end = 0;
    insert(dest, n, o);
  }
}

void value_sett::get_if_value_set(
  const if2t &ifval,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type,
  bool under_deref) const
{
  // This expression might evaluate to either side of this if (assuming that
  // the simplifier couldn't simplify it away. Grab the value set from either
  // side.
  object_mapt true_set, false_set;
  get_value_set_rec_cached(
    ifval.true_value, true_set, suffix, original_type, under_deref);
  get_value_set_rec_cached(
    ifval.false_value, false_set, suffix, original_type, under_deref);

  /* A constant arm is an offset the walk does not follow, so it may take the
   * address out of the object it is added to: unknown, as a nondet one is.
   * See docs/design/pointer-integer-provenance.md. */
  if (!under_deref && (true_set.empty() || false_set.empty()))
    insert(dest, unknown2tc(original_type), BigInt(0));

  make_union(dest, true_set);
  make_union(dest, false_set);
}

void value_sett::record_array_member(
  objectt &o,
  const expr2tc &object,
  const type2tc &array_type,
  const BigInt &element_size)
{
  if (
    !o.offset_is_set || o.offset.is_negative() || !is_struct_type(object) ||
    is_null_object2t(object) || !is_array_type(array_type) ||
    to_array_type(array_type).size_is_infinite)
    return;
  // A [0] or [1] array may be indexed past its end on purpose, as a flexible
  // array member, so only a longer array bounds the pointer.
  BigInt size = type_byte_size_default(array_type, 0);
  if (size > element_size)
  {
    o.member_begin = o.offset.to_uint64();
    o.member_end = o.member_begin + size.to_uint64();
  }
}

expr2tc value_sett::to_expr(
  object_mapt::const_iterator it,
  bool name_array_member) const
{
  const expr2tc &object = object_numbering[it->first];

  if (is_invalid2t(object) || is_unknown2t(object))
    return object;

  expr2tc offs;
  if (it->second.offset_is_set)
    offs = gen_ulong(it->second.offset.to_int64());
  else
    offs = unknown2tc(index_type2());

  // Name the array member the pointer stays in, so that a dereference
  // addresses it instead of splitting over every member of the object.
  expr2tc target = object;
  if (name_array_member)
  {
    // The dereference treats a member object as one named here, and no other.
    target = get_base_object(object);
    // A known offset is resolved against the whole object.
    if (it->second.has_member() && !it->second.offset_is_set)
    {
      expr2tc member =
        array_member_at(target, it->second.member_begin, it->second.member_end);
      if (!is_nil_expr(member))
        target = member;
    }
  }

  expr2tc obj = object_descriptor2tc(
    object->type, target, offs, it->second.offset_alignment);
  return obj;
}

bool value_sett::make_union(const value_sett::valuest &new_values, bool keepnew)
{
  // At a control-flow merge cur and new_values both descend from the
  // pre-branch snapshot and share most of their structure, so a structural
  // diff visits only the paths' divergence — O(|diff|), not O(|map|). That
  // keeps merge_value_sets linear in the divergence rather than the
  // tracked-symbol count on branch-heavy inputs.
  //
  // added() fires for a key in new_values not in cur, removed() for a
  // key in cur not in new_values (kept, no action). Collect writes and
  // apply after the walk — the diff traverses the immutable map.
  std::vector<std::pair<irep_idt, entryt>> updates;
  values.diff(
    new_values,
    [&](const auto &nv) {
      const entryt &e = nv.second;
      if (
        has_prefix(id2string(e.identifier), "value_set::dynamic_object") ||
        e.identifier == "value_set::return_value" || keepnew)
        updates.emplace_back(nv.first, e);
    },
    [](const auto &) {},
    [&](const auto &cv, const auto &nv) {
      object_mapt trial = cv.second.object_map;
      if (make_union(trial, nv.second.object_map))
      {
        entryt upd(cv.second.identifier, cv.second.suffix);
        upd.object_map = std::move(trial);
        updates.emplace_back(cv.first, std::move(upd));
      }
    });

  for (auto &u : updates)
    values.set(u.first, std::move(u.second));
  return !updates.empty();
}

bool value_sett::make_union(object_mapt &dest, const object_mapt &src) const
{
  bool result = false;

  // Merge the pointed at objects in src into dest.
  for (object_mapt::const_iterator it = src.begin(); it != src.end(); ++it)
  {
    if (insert(dest, it))
      result = true;
  }

  return result;
}

void value_sett::get_value_set(
  const expr2tc &expr,
  value_setst::valuest &dest,
  bool name_array_member) const
{
  object_mapt object_map;
  // Fetch all values into object_map,
  get_value_set(expr, object_map);

  // Convert values into expressions to return.
  for (object_mapt::const_iterator it = object_map.begin();
       it != object_map.end();
       ++it)
    dest.push_back(to_expr(it, name_array_member));
}

void value_sett::get_value_set(const expr2tc &expr, object_mapt &dest) const
{
  // Simplify expr if possible,
  expr2tc new_expr = expr;
  simplify(new_expr);

  // Then, start fetching values.
  get_value_set_rec_cached(new_expr, dest, "", new_expr->type);
}

/// An operand whose set holds nothing but `unknown` carries no object
/// information, so it must not veto the other operand's. Letting it count as
/// non-empty dropped the whole expression to `unknown`, which is how an address
/// round-tripped through uintptr_t arithmetic lost the object it still pointed
/// at once a multiply had made one side unknown (#6545).
///
/// The `unknown` is carried into @p dest rather than discarded: the arithmetic
/// may equally land outside every known object, and dropping that alternative
/// would delete the `invalid pointer` property and hide a wild dereference.
/// See docs/design/pointer-integer-provenance.md.
///
/// An integer variable that holds a constant has a set of only `null` (for 0)
/// or `invalid` (any other value), so `base + off` with `off` such a variable
/// lost `base`'s object the same way (#695). That operand is an offset only
/// when the other names an object, and it is carried as `unknown`: kept as
/// `null`, the set would read as exhaustive and a sum landing outside every
/// object would go unchecked.
void value_sett::retire_objectless_operand(
  object_mapt &op0_set,
  object_mapt &op1_set,
  object_mapt &dest) const
{
  auto is_objectless = [](const auto &e) {
    const expr2tc &o = object_numbering[e.first];
    return is_unknown2t(o) || is_invalid2t(o) || is_null_object2t(o);
  };
  auto carries_no_object = [](const object_mapt &m) {
    return !m.empty() && std::all_of(m.begin(), m.end(), [](const auto &e) {
      return is_unknown2t(object_numbering[e.first]);
    });
  };
  auto holds_constant = [&](const object_mapt &m, const object_mapt &other) {
    return !m.empty() && std::all_of(m.begin(), m.end(), is_objectless) &&
           !std::all_of(other.begin(), other.end(), is_objectless);
  };
  auto retire = [&](object_mapt &m, const object_mapt &other) {
    if (carries_no_object(m) && !other.empty())
      make_union(dest, m);
    else if (holds_constant(m, other))
      for (const auto &e : m)
        insert(dest, unknown2tc(object_numbering[e.first]->type), BigInt(0));
    else
      return false;
    m.clear();
    return true;
  };

  if (!retire(op0_set, op1_set))
    retire(op1_set, op0_set);
}

/* Longest-match is unambiguous because two distinct names can only both
 * boundary-match when one is the other followed by '.' or '[', which no name
 * clang emits can be. A tie is therefore a duplicate name, and resolves to
 * nullopt as the lookup in struct_union_get_component_number does. */
std::optional<std::pair<size_t, size_t>> match_leading_component(
  const std::vector<irep_idt> &names,
  const std::string &rest)
{
  size_t len = 0, matches = 0, no = 0;

  for (size_t i = 0; i < names.size(); i++)
  {
    const std::string &name = names[i].as_string();
    if (name.size() < len || rest.compare(0, name.size(), name) != 0)
      continue;
    if (
      rest.size() > name.size() && rest[name.size()] != '.' &&
      rest[name.size()] != '[')
      continue;

    matches = name.size() == len ? matches + 1 : 1;
    len = name.size();
    no = i;
  }

  if (matches != 1)
    return std::nullopt;
  return std::make_pair(no, len);
}

/* The object and offset whose bytes [offset, offset + n) @p expr reassembles,
 * in little-endian order, when it is a concat of byte extracts from one object
 * at constant offsets. */
static std::optional<std::pair<expr2tc, BigInt>>
stitched_bytes(const expr2tc &expr)
{
  std::vector<const byte_extract2t *> leaves;
  std::function<bool(const expr2tc &)> collect = [&](const expr2tc &e) {
    if (is_concat2t(e))
      return collect(to_concat2t(e).side_1) && collect(to_concat2t(e).side_2);
    if (!is_byte_extract2t(e) || e->type->get_width() != 8)
      return false;
    leaves.push_back(&to_byte_extract2t(e));
    return true;
  };
  if (!collect(expr))
    return std::nullopt;

  const byte_extract2t &low = *leaves.back();
  if (!is_constant_int2t(low.source_offset))
    return std::nullopt;
  const BigInt offset = to_constant_int2t(low.source_offset).value;
  for (size_t i = 0; i < leaves.size(); ++i)
  {
    const byte_extract2t &be = *leaves[i];
    if (
      be.big_endian || be.source_value != low.source_value ||
      !is_constant_int2t(be.source_offset) ||
      to_constant_int2t(be.source_offset).value !=
        offset + BigInt(leaves.size() - 1 - i))
      return std::nullopt;
  }
  return std::make_pair(low.source_value, offset);
}

/* The suffixes naming a `target` held at @p offset in `type`, or held anywhere
 * in it when @p offset_known is false. A union contributes every member the
 * offset lands in, as the member2t arm of get_value_set_rec_cached does, since
 * an offset alone cannot say which one is live. The walks themselves sit beside
 * the forward ones they invert, in util/expr/type_byte_size. */
static std::vector<std::string> offset_paths(
  const type2tc &type,
  const BigInt &offset,
  bool offset_known,
  const type2tc &target,
  const namespacet &ns)
{
  /* The descriptor already names the object being dereferenced, which the
   * caller's unrefined lookup covers, so there is no path to add. Both walks
   * would otherwise yield the empty path and have the caller repeat it. */
  const type2tc followed = ns.follow(type);
  if (
    (!offset_known || offset == 0) &&
    (followed == target ||
     (is_pointer_type(followed) && is_pointer_type(target))))
    return {};

  /* A pointer read as another pointer type, as Kani's transmute of
   * DynMetadata to *const () is, still names the pointer at that offset
   * (#10889). */
  return offset_known ? member_paths_at_offset(type, offset, target, ns, true)
                      : member_paths_of_type(type, target, ns);
}

/* The paths that alias @p suffix in @p type. A union's arms overlay one
 * another, so a pointer stored under one arm is what a read through any other
 * arm names, and the suffix the member2t arm spells for such a read need not
 * fit the arm it names -- `u.b.q` on `union { struct A a; struct B b; }` is
 * spelled ".a.q" for the `a` arm, which has no `q`. The walk therefore stops
 * where the suffix stops fitting, and the offset reached there is where the
 * read sits. Crossing no union means nothing aliases and the caller's own
 * lookup is the whole answer. */
static std::vector<std::string> union_alias_paths(
  const type2tc &type_in,
  const std::string &suffix,
  const type2tc &target,
  const namespacet &ns)
{
  type2tc type = ns.follow(type_in);
  BigInt offset_bits = 0;
  bool crossed_union = false;
  std::string rest = suffix;

  while (!rest.empty() && rest[0] == '.' &&
         (is_struct_type(type) || is_union_type(type)))
  {
    const std::vector<irep_idt> names = struct_union_member_names(type);
    auto comp = match_leading_component(names, rest.substr(1));
    if (!comp)
      break;

    try
    {
      if (is_union_type(type))
        crossed_union = true;
      else
        offset_bits += member_offset_bits(type, names[comp->first], &ns);
    }
    /* A member of no constant size leaves the offset unplaceable, as it does
     * for the forward walk this inverts. */
    catch (const array_type2t::array_size_excp &)
    {
      return {};
    }

    type = ns.follow(struct_union_members(type)[comp->first]);
    rest = rest.substr(1 + comp->second);
  }

  /* A bitfield is not addressable, so no pointer sits at a bit offset. */
  if (!crossed_union || offset_bits % 8 != 0)
    return {};

  return member_paths_at_offset(type_in, offset_bits / 8, target, ns);
}

/* The byte offset and type of the member @p suffix names in @p type, or
 * nullopt when the suffix does not name a whole, constantly placed member. */
static std::optional<std::pair<BigInt, type2tc>> suffix_location(
  const type2tc &type_in,
  const std::string &suffix,
  const namespacet &ns)
{
  type2tc type = ns.follow(type_in);
  BigInt offset_bits = 0;
  std::string rest = suffix;

  while (!rest.empty())
  {
    if (rest[0] != '.' || !(is_struct_type(type) || is_union_type(type)))
      return std::nullopt;

    const std::vector<irep_idt> names = struct_union_member_names(type);
    auto comp = match_leading_component(names, rest.substr(1));
    if (!comp)
      return std::nullopt;

    try
    {
      if (is_struct_type(type))
        offset_bits += member_offset_bits(type, names[comp->first], &ns);
    }
    catch (const array_type2t::array_size_excp &)
    {
      return std::nullopt;
    }

    type = ns.follow(struct_union_members(type)[comp->first]);
    rest = rest.substr(1 + comp->second);
  }

  if (offset_bits % 8 != 0)
    return std::nullopt;
  return std::make_pair(offset_bits / 8, type);
}

void value_sett::get_constant_value_set(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type,
  bool under_deref) const
{
  if (is_constant_struct2t(expr) && !suffix.empty() && suffix[0] == '.')
  {
    get_constant_struct_value_set(
      expr, dest, suffix, original_type, under_deref);
    return;
  }

  /* Constant numbers aren't pointers when not under a dereference; the null
   * check for those is in the value set code for symbols. */
  if (!under_deref)
    return;

  if (is_constant_int2t(expr))
  {
    const constant_int2t &ci = to_constant_int2t(expr);
    if (ci.value.is_zero())
      insert(dest, null_object2tc(expr->type), BigInt(0));
    else if (is_signedbv_type(expr->type) || is_unsignedbv_type(expr->type))
      insert(dest, invalid2tc(original_type), BigInt(0));
    else
      insert(dest, unknown2tc(original_type), BigInt(0));
  }
  else if (is_constant_union2t(expr))
    get_constant_union_value_set(expr, dest, suffix, original_type);
}

/* A constant struct holds its members' values here, so no suffixed symbol name
 * exists for the symbol case to look up and the caller's ".field" has to select
 * one now; leaving the set empty resolves a write through a pointer held in a
 * member to no object (finding R29, esbmc/esbmc#6774). One component is
 * consumed per level, so nesting follows the same rule. */
void value_sett::get_constant_struct_value_set(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type,
  bool under_deref) const
{
  const constant_struct2t &cs = to_constant_struct2t(expr);
  const std::string rest = suffix.substr(1);
  const std::vector<irep_idt> names = struct_union_member_names(expr->type);
  auto comp = match_leading_component(names, rest);

  if (comp && comp->first < cs.datatype_members.size())
  {
    get_value_set_rec_cached(
      cs.datatype_members[comp->first],
      dest,
      rest.substr(comp->second),
      original_type,
      under_deref);
    return;
  }

  /* Unanalysable is unknown, not nothing, as the tail of
   * get_value_set_rec_cached has it: an empty set asserts "points at nothing"
   * to every consumer. */
  insert(dest, unknown2tc(original_type), BigInt(0));
}

/* Only the initialised member's value is in a union literal, and the caller
 * names it in the suffix, so consume that component as the struct case does. A
 * component naming any other member is punning this cannot follow, and passes
 * through unconsumed. */
void value_sett::get_constant_union_value_set(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type) const
{
  const constant_union2t &cu = to_constant_union2t(expr);
  // A member-less union's constant holds nothing that can point (#7498).
  if (cu.datatype_members.empty())
    return;
  std::string rest = suffix;

  if (!rest.empty() && rest[0] == '.')
  {
    const std::vector<irep_idt> names = struct_union_member_names(expr->type);
    auto comp = match_leading_component(names, rest.substr(1));
    if (comp && names[comp->first] == cu.init_field)
      rest = rest.substr(1 + comp->second);
  }

  get_value_set_rec_cached(cu.datatype_members[0], dest, rest, original_type);
}

std::optional<BigInt> value_sett::constant_pointer_arith_offset(
  const expr2tc &non_ptr_op,
  const type2tc &subtype,
  bool subtracting) const
{
  // Calculate the offset caused by this addition, in _bytes_. Involves
  // pointer arithmetic. We also use the _perceived_ type of what we're
  // adding or subtracting from/to, it might be being typecasted.
  BigInt total_offs(0);
  bool is_const = false;
  try
  {
    if (is_constant_int2t(non_ptr_op))
    {
      const BigInt &val = to_constant_int2t(non_ptr_op).value;
      if (!val.is_zero())
      {
        BigInt elem_size = 1;
        if (!is_nil_type(subtype))
        {
          if (is_empty_type(subtype))
            throw type2t::symbolic_type_excp();

          // Potentially rename,
          elem_size = type_byte_size(subtype, &ns);
        }
        total_offs = val * elem_size;
      }
      is_const = true;
    }
  }
  catch (const array_type2t::dyn_sized_array_excp &e)
  { // Nondet'ly sized.
  }
  catch (const array_type2t::inf_sized_array_excp &e)
  {
  }
  catch (const type2t::symbolic_type_excp &e)
  {
    // This vastly annoying piece of code is making operations on void
    // pointers, or worse. If a void pointer, treat the multiplier of the
    // addition as being one. If not void pointer, throw cookies.
    if (!is_empty_type(subtype))
    {
      log_error(
        "Pointer arithmetic on type where we can't determine size\n{}",
        *subtype);
      abort();
    }
    total_offs = to_constant_int2t(non_ptr_op).value;
    is_const = true;
  }

  if (!is_const)
    return std::nullopt;

  // Every arm above produces a magnitude, so the direction is applied once
  // here; applying it inside the try block alone left void-pointer
  // subtraction moving forwards (#7127).
  if (subtracting)
    total_offs.negate();

  return total_offs;
}

/* The constant operand of a bitwise operator, if it has one. */
static const BigInt *bitwise_constant_operand(const expr2tc &expr)
{
  for (unsigned i = 0; i < 2; ++i)
    if (is_constant_int2t(*expr->get_sub_expr(i)))
      return &to_constant_int2t(*expr->get_sub_expr(i)).value;
  return nullptr;
}

/* `addr & mask` returns addr unchanged when every bit the mask clears is below
 * the alignment addr is known to have: the object's base is aligned to its
 * natural alignment and a known offset adds to it. */
static bool mask_keeps_address(
  const value_sett::objectt &object,
  uint64_t natural_align,
  const BigInt &mask)
{
  if (!object.offset_is_set || mask.is_negative())
    return false;
  const BigInt pointer_range =
    power(BigInt(2), BigInt(config.ansi_c.pointer_width()));
  if (mask >= pointer_range)
    return false;
  const uint64_t offset = object.offset.is_negative()
                            ? (-object.offset).to_uint64()
                            : object.offset.to_uint64();
  // The address is only known to be aligned to the largest power of two that
  // divides both, so take the lowest set bit of the gcd (gcd(6, x) is 2, not
  // 6).
  const uint64_t known = std::gcd(natural_align, offset);
  const uint64_t alignment = known & (~known + 1);
  const BigInt cleared = pointer_range - 1 - mask;
  return cleared < BigInt(alignment);
}

void value_sett::offset_pointer_arith_objects(
  const object_mapt &pointer_expr_set,
  const expr2tc &ptr_op,
  const std::optional<BigInt> &total_offs,
  object_mapt &dest) const
{
  const bool is_const = total_offs.has_value();
  /* A nondet offset moves the pointer by a multiple of its pointee's size,
   * which need not be the object's element size: (uint64_t *)s + j into an
   * array of 6-byte structs is 2-byte aligned, not 6 (#10088). */
  uint64_t step = 1;
  if (is_const)
    step = total_offs->is_negative() ? (-*total_offs).to_uint64()
                                     : total_offs->to_uint64();
  else if (is_pointer_type(ptr_op))
  {
    try
    {
      step =
        type_byte_size(to_pointer_type(ptr_op->type).subtype, &ns).to_uint64();
    }
    catch (const array_type2t::array_size_excp &)
    {
      // A VLA pointee: keep the byte step.
    }
  }

  for (const auto &it : pointer_expr_set)
  {
    objectt object = it.second;

    if (is_const && object.offset_is_set)
    {
      // Both are const; we can accumulate offsets;
      object.offset += *total_offs;
    }
    else
    {
      // The offset is now a multiple of whatever divides both the old offset
      // (or its alignment) and the step, capped by the object's natural
      // alignment.
      uint64_t old_align = object.offset_alignment;
      if (object.offset_is_set)
        old_align = object.offset.is_negative() ? (-object.offset).to_uint64()
                                                : object.offset.to_uint64();
      object.offset_is_set = false;
      object.offset_alignment = std::gcd(
        std::gcd(old_align, step),
        uint64_t(get_natural_alignment(object_numbering[it.first])));
    }

    // Once updated, store object reference into destination map.
    insert(dest, it.first, object);
  }
}

/* What @p sym points at, looked up under the path the read spells and -- when
 * nothing is keyed there -- under the paths a union arm it crosses aliases.
 * Writing `u.s.p` and reading `u.q` keys the one and asks for the other, which
 * would otherwise leave the read unknown and its dereference unconstrained.
 * Looking the aliases up rather than recursing keeps the aliases of an alias
 * out of it, which would not terminate. Returns whether anything was found. */
bool value_sett::get_symbol_value_set(
  const symbol2t &sym,
  const expr2tc &expr,
  const std::string &suffix,
  const type2tc &original_type,
  object_mapt &dest) const
{
  /* For level2_global symbols (global variables renamed during symbolic
   * execution) the value set is indexed by the level0/level1_global name, so
   * the lookup uses the base name rather than the level2 one, unless this
   * generation has a set of its own. The suffix distinguishes any arrays or
   * members picked out at a higher level. */
  const std::string base_name =
    (sym.rlevel == symbol2t::renaming_level::level2_global &&
     !has_generation(sym))
      ? sym.thename.as_string()
      : sym.get_symbol_name();

  const entryt *v = values.find(base_name + suffix);
  if (v != nullptr)
  {
    make_union(dest, v->object_map);
    return true;
  }

  bool aliased = false;
  for (const std::string &path :
       union_alias_paths(expr->type, suffix, original_type, ns))
  {
    const entryt *a = values.find(base_name + path);
    if (a != nullptr)
    {
      make_union(dest, a->object_map);
      aliased = true;
    }
  }
  return aliased;
}

void value_sett::get_value_set_rec_cached(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type,
  bool under_deref) const
{
  const bool outermost = rec_cache == nullptr;
  std::optional<rec_cachet> own;
  if (outermost)
  {
    own.emplace();
    rec_cache = &*own;
  }

  /* Declared after `own`, so the pointer is cleared before the map it names
   * is destroyed. */
  struct scopet
  {
    const value_sett &v;
    bool outermost;
    ~scopet()
    {
      if (outermost)
        v.rec_cache = nullptr;
    }
  } scope{*this, outermost};

  /* Strong references taken before the walk: they keep the keyed nodes alive
   * for the cache's lifetime, so no address can be freed and recycled into a
   * false hit, and they raise the refcount enough that detach() cannot rewrite
   * a keyed node in place. Callers pass references *into* other nodes here
   * (`new_expr->type`, `obj->type`), so binding them locally is what makes the
   * key and the retained container provably name the same node. */
  const expr2tc keyed_expr = expr;
  const type2tc keyed_type = original_type;
  rec_cache_keyt key{keyed_expr.get(), suffix, keyed_type.get(), under_deref};

  auto cached = rec_cache->find(key);
  if (cached != rec_cache->end())
  {
    make_union(dest, std::get<2>(cached->second));
    return;
  }

  object_mapt produced;
  get_value_set_rec(expr, produced, suffix, original_type, under_deref);
  make_union(dest, produced);
  rec_cache->emplace(
    std::move(key),
    std::make_tuple(keyed_expr, keyed_type, std::move(produced)));
}

void value_sett::get_value_set_rec(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type,
  bool under_deref) const
{
  if (is_unknown2t(expr) || is_invalid2t(expr))
  {
    // Unknown / invalid exprs mean we just point at something unknown (and
    // potentially invalid).
    insert(dest, unknown2tc(original_type), BigInt(0));
    return;
  }

  if (is_index2t(expr))
  {
    // This is an index, fetch values from the array being indexed.
    const index2t &idx = to_index2t(expr);

#ifndef NDEBUG
    /* A vector is indexed like an array and its elements sit at the same
     * offsets, so both are sources here (#7907). */
    const type2tc &source_type = idx.source_value->type;
    assert(is_array_or_vector_type(source_type));
#endif

    // Attach '[]' to the suffix, identifying the variable tracking all the
    // pointers in this array.
    get_value_set_rec_cached(
      idx.source_value, dest, "[]" + suffix, original_type);
    return;
  }

  if (is_member2t(expr))
  {
    // We're selecting a member variable of a structure: fetch the values it
    // might point at.
    const member2t &memb = to_member2t(expr);

#ifndef NDEBUG
    const type2tc &source_type = memb.source_value->type;
    assert(
      is_struct_type(source_type) || is_union_type(source_type) ||
      is_complex_type(source_type));
#endif

    irep_idt single_source;
    if (is_struct_type(memb.source_value) || is_complex_type(memb.source_value))
      single_source = memb.member;
    else if (is_constant_union2t(memb.source_value))
      single_source = to_constant_union2t(memb.source_value).init_field;
    if (!single_source.empty())
    {
      // Add '.$field' to the suffix, identifying the member from the other
      // members of the struct's variable.
      get_value_set_rec_cached(
        memb.source_value,
        dest,
        "." + single_source.as_string() + suffix,
        original_type);
    }
    else
    {
      /* We have a member of a union. The value-set of it is the same as the
       * union of the value-sets of each member. */
      assert(is_union_type(memb.source_value->type));
      for (const irep_idt &name :
           struct_union_member_names(memb.source_value->type))
        get_value_set_rec_cached(
          memb.source_value,
          dest,
          "." + name.as_string() + suffix,
          original_type);
    }
    return;
  }

  if (is_if2t(expr))
  {
    get_if_value_set(to_if2t(expr), dest, suffix, original_type, under_deref);
    return;
  }

  if (is_address_of2t(expr))
  {
    // The set of things this expression might point at is the set of things
    // that might be the operand to this address-of. So, get the reference set
    // of things it refers to, rather than the value set (of things it points
    // to).
    const address_of2t &addrof = to_address_of2t(expr);
    get_reference_set(addrof.ptr_obj, dest);
    return;
  }

  if (is_dereference2t(expr))
  {
    // Fetch the set of things that this dereference might point at... That
    // means if we have the code:
    //   int *a = NULL;
    //   int **b = &a;
    //   *b;
    // Then we're evaluating the final line, what does *b point at? To do this,
    // take all the things that (*b) refers to, which performs the actual
    // dereference itself. We then have a list of things that b might point at
    // (in this case just a); so we then compute the value set of all those
    // things.
    object_mapt reference_set;
    // Get reference set of dereference; this evaluates the dereference itself.
    get_reference_set(expr, reference_set);

    // Then get the value set of all the pointers we might dereference to.
    for (const auto &it1 : reference_set)
    {
      const expr2tc &object = object_numbering[it1.first];
      get_value_set_rec_cached(object, dest, suffix, original_type);

      /* `&s.p` refers to the struct symbol with the member erased into a byte
       * offset, so the lookup above asks for `s`, which nothing keys -- the
       * pointer held in `s.p` is invisible and a race through it is pruned
       * (R31, esbmc/esbmc#6774). Ask again under the paths that offset spells
       * out. The match is on the dereferenced type, or at a constant offset on
       * any pointer when it is one, so nothing is claimed that is not there --
       * and equally, a cast to a non-pointer type puts the member back out of
       * reach. An offset that is not constant selects no single path, so
       * every path of the right type is taken instead (R32). */
      for (const std::string &path : offset_paths(
             object->type,
             it1.second.offset,
             it1.second.offset_is_set,
             expr->type,
             ns))
        get_value_set_rec_cached(object, dest, path + suffix, original_type);
    }

    return;
  }

  // Handle constant arrays being indexed (e.g., function pointer dispatch
  // tables)
  if (is_constant_array_of2t(expr) || is_constant_array2t(expr))
  {
    if (!suffix.empty() && suffix[0] == '[')
    {
      std::string remaining_suffix = suffix.substr(2); // Remove "[]" prefix
      expr->foreach_operand(
        [this, &dest, &remaining_suffix, &original_type](const expr2tc &e) {
          get_value_set_rec_cached(e, dest, remaining_suffix, original_type);
        });
      return;
    }
  }

  if (is_constant_expr(expr))
  {
    get_constant_value_set(expr, dest, suffix, original_type, under_deref);
    return;
  }

  if (is_typecast2t(expr) || is_bitcast2t(expr))
  {
    get_cast_value_set(expr, dest, suffix, original_type, under_deref);
    return;
  }

  if (is_sideeffect2t(expr))
  {
    // Consider a (potentially memory allocating) side effect. Perform crazy
    // black (and possibly broken) magic to track said memory during static
    // analysis.
    // During symbolic execution, the only assignments handed to value_sett
    // have all the sideeffects taken out of them (as they're SSA assignments),
    // so this is never triggered.
    const sideeffect2t &side = to_sideeffect2t(expr);
    switch (side.kind)
    {
    case sideeffect2t::allockind::alloca:
    case sideeffect2t::allockind::realloc:
    case sideeffect2t::allockind::malloc:
    {
      assert(suffix == "");
      const type2tc &dynamic_type = side.alloctype;

      expr2tc locnum = gen_ulong(location_number);
      expr2tc dynobj = dynamic_object2tc(dynamic_type, locnum, false, false);

      insert(dest, dynobj, BigInt(0));
      return;
    }

    case sideeffect2t::allockind::cpp_new:
    case sideeffect2t::allockind::cpp_new_arr:
    {
      assert(suffix == "");
      assert(is_pointer_type(side.type));

      expr2tc locnum = gen_ulong(location_number);

      const pointer_type2t &ptr = to_pointer_type(side.type);

      expr2tc dynobj = dynamic_object2tc(ptr.subtype, locnum, false, false);

      insert(dest, dynobj, BigInt(0));
      return;
    }

    case sideeffect2t::allockind::nondet:
      // Introduction of nondeterminism does not introduce new pointer vars
      return;

    default:
      log_error("Unexpected side-effect: {}", *expr);
      throw vsa_not_implemented_exception();
    }
  }

  if (is_constant_struct2t(expr))
  {
    // The use of an explicit constant struct value evaluates to it's address.
    expr2tc tmp = address_of2tc(expr->type, expr);
    insert(dest, tmp, BigInt(0));
    return;
  }

  if (is_with2t(expr))
  {
    // Consider an array/struct update: the pointer we evaluate to may be in
    // the base array/struct, or depending on the index may be the update value.
    const with2t &with = to_with2t(expr);

    // Always get the base array/struct values
    object_mapt tmp_map0;
    get_value_set_rec_cached(
      with.source_value, tmp_map0, suffix, original_type);
    make_union(dest, tmp_map0);

    // Only consider the update value if we're actually accessing an element
    // that could be the updated one
    bool should_include_update = false;

    if (is_array_type(with.source_value->type))
    {
      // For arrays: if suffix indicates array access, we might hit the updated
      // element
      if (suffix.empty() || suffix.find("[]") == 0)
        should_include_update = true;
    }
    else if (
      is_struct_type(with.source_value->type) ||
      is_union_type(with.source_value->type))
    {
      // For structs: check if the suffix matches the updated field
      if (is_constant_string2t(with.update_field))
      {
        const std::string &updated_field =
          to_constant_string2t(with.update_field).value.as_string();
        std::string expected_suffix = "." + updated_field;

        // Include update if suffix matches the updated field or is empty
        if (suffix.empty() || suffix.find(expected_suffix) == 0)
          should_include_update = true;
      }
      else
      {
        // Unknown which field is being updated, be conservative
        should_include_update = true;
      }
    }
    else
    {
      // Unknown type, be conservative
      should_include_update = true;
    }

    if (should_include_update)
    {
      object_mapt tmp_map2;
      get_value_set_rec_cached(with.update_value, tmp_map2, "", original_type);
      make_union(dest, tmp_map2);
    }

    return;
  }

  if (is_constant_array_of2t(expr) || is_constant_array2t(expr))
  {
    // these are supposed to be done by assign()
    assert(0 && "Encountered array irep in get_value_set_rec_cached");
    return;
  }

  if (is_dynamic_object2t(expr))
  {
    const dynamic_object2t &dyn = to_dynamic_object2t(expr);

    assert(is_constant_int2t(dyn.instance));
    const constant_int2t &intref = to_constant_int2t(dyn.instance);
    std::string idnum = integer2string(intref.value);
    const std::string name = "value_set::dynamic_object" + idnum + suffix;

    // look it up
    const entryt *v = values.find(name);

    if (v != nullptr)
    {
      make_union(dest, v->object_map);
      return;
    }
  }

  if (is_concat2t(expr))
  {
    get_byte_stitching_value_set(expr, dest, suffix, original_type);
    return;
  }

  if (is_byte_extract2t(expr))
  {
    get_byte_extract_value_set(
      to_byte_extract2t(expr), dest, suffix, original_type);
    return;
  }

  if (is_byte_update2t(expr))
  {
    const byte_update2t &bu = to_byte_update2t(expr);
    get_value_set_rec_cached(bu.source_value, dest, suffix, original_type);
    /* The bytes written may be a pointer's, as when memcpy copies one into an
     * integer (#13399) or a struct of pointers is stored over an integer array
     * (#13397); a read of them back must still find its object. */
    get_written_bytes_value_set(
      bu.update_value, bu.update_value->type, "", dest, original_type);
    return;
  }

  if (is_bitor2t(expr) || is_bitand2t(expr) || is_bitxor2t(expr))
  {
    assert(expr->get_num_sub_exprs() == 2);
    // A bitwise operation on an address, e.g. aligning it with a mask, moves
    // it by an amount that depends on the address itself, so the operand's
    // offset no longer holds (#677). A constant operand is a mask, not a
    // pointer: read under a dereference it became `invalid`, which kept an
    // enclosing add from retiring this operand and lost the other's object.
    object_mapt operand_set;
    get_value_set_rec_cached(
      *expr->get_sub_expr(0), operand_set, suffix, original_type, false);
    get_value_set_rec_cached(
      *expr->get_sub_expr(1), operand_set, suffix, original_type, false);
    const BigInt *mask =
      is_bitand2t(expr) ? bitwise_constant_operand(expr) : nullptr;
    object_mapt moved;
    for (const auto &it : operand_set)
    {
      if (
        mask &&
        mask_keeps_address(
          it.second, get_natural_alignment(object_numbering[it.first]), *mask))
        insert(dest, it.first, it.second);
      else
        insert(moved, it.first, it.second);
    }
    offset_pointer_arith_objects(moved, expr, std::nullopt, dest);
    return;
  }

  if (is_symbol2t(expr))
  {
    // This is a symbol, and if it's a pointer then this expression might
    // evaluate to what it points at. So, return this symbols value set.
    const symbol2t &sym = to_symbol2t(expr);

    // If it's null however, create a null_object2t with the appropriate type.
    if (sym.thename == "NULL" && is_pointer_type(expr))
    {
      const pointer_type2t &ptr_ref = to_pointer_type(expr->type);
      expr2tc tmp = null_object2tc(ptr_ref.subtype);
      insert(dest, tmp, BigInt(0));
      return;
    }

    if (sym.rlevel == symbol2t::renaming_level::level1_global)
      assert(sym.level1_num == 0);
    /* These assertions do not hold during value_sett::assign():
     * - level2 (non-global): the RHS can be an L2 symbol (e.g. pthread_create)
     * - level2_global: global variables renamed during symbolic execution
    appear
     *   as L2_global symbols; their value set is looked up via the base name.
    // assert(sym.rlevel != symbol2t::renaming_level::level2);
    // assert(sym.rlevel != symbol2t::renaming_level::level2_global);
     */

    if (get_symbol_value_set(sym, expr, suffix, original_type, dest))
      return;
  }

  if (is_add2t(expr) || is_sub2t(expr))
  {
    // Consider pointer arithmetic. This takes takes the form of finding the
    // value sets of the operands, then speculating on how the addition /
    // subtraction affects the offset.
    // In order to facilitate value-set tracking through integer -> pointer
    // casts, all arithmetic add/sub expressions are analyzed.

    // find the pointer operand
    // XXXjmorse - polymorphism.
    const expr2tc &op0 =
      (is_add2t(expr)) ? to_add2t(expr).side_1 : to_sub2t(expr).side_1;
    const expr2tc &op1 =
      (is_add2t(expr)) ? to_add2t(expr).side_2 : to_sub2t(expr).side_2;

    assert(
      (!is_pointer_type(expr) ||
       !(is_pointer_type(op0) && is_pointer_type(op1))) &&
      "Cannot have pointer arithmetic with two pointers as operands");

    // Find out what the pointer operand points at, and suck that data into
    // new object maps.
    object_mapt op0_set;
    if (!is_pointer_type(op1))
      get_value_set_rec_cached(op0, op0_set, "", op0->type, false);

    object_mapt op1_set;
    if (!is_pointer_type(op0))
      get_value_set_rec_cached(op1, op1_set, "", op1->type, false);

    /* TODO: The case that both, op0_set and op1_set, are non-empty is not
     *       handled, yet. */

    retire_objectless_operand(op0_set, op1_set, dest);

    if (op0_set.empty() != op1_set.empty())
    {
      bool op0_is_ptr = !op0_set.empty();

      const expr2tc &ptr_op = op0_is_ptr ? op0 : op1;
      const expr2tc &non_ptr_op = op0_is_ptr ? op1 : op0;
      const object_mapt &pointer_expr_set = op0_is_ptr ? op0_set : op1_set;

      type2tc subtype;
      if (is_pointer_type(ptr_op))
        subtype = to_pointer_type(ptr_op->type).subtype;

      // For each object, update its offset data according to the integer
      // offset to this expr. Potential outcomes are keeping it nondet, making
      // it nondet, or calculating a new static offset.
      offset_pointer_arith_objects(
        pointer_expr_set,
        ptr_op,
        constant_pointer_arith_offset(non_ptr_op, subtype, is_sub2t(expr)),
        dest);

      return;
    }
  }

  // If none of those expressions matched, then we don't really know what this
  // expression evaluates to. So just record it as being unknown.
  log_debug(
    "value-set",
    "unknown expr {} of type {} -> inserting unknown value",
    get_expr_id(expr),
    get_type_id(expr->type));
  expr2tc tmp = unknown2tc(original_type);
  insert(dest, tmp, BigInt(0));
}

/* An aggregate read as a differently shaped one, as Kani's
 * NonNull::<[u8]>::from_ref reads a slice { data, len } as
 * { pointer: { 0: { data, len } } } (#10936), spells the suffix in the
 * extract's members. The source member at the same byte offset is what it
 * names; looking the suffix up on the source instead finds no member. */
bool value_sett::get_reshaped_aggregate_value_set(
  const byte_extract2t &be,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type) const
{
  const type2tc source_type = ns.follow(be.source_value->type);
  if (
    suffix.empty() || !is_constant_int2t(be.source_offset) ||
    !(is_struct_type(source_type) || is_union_type(source_type)))
    return false;

  const auto loc = suffix_location(be.type, suffix, ns);
  if (!loc)
    return false;

  const std::vector<std::string> paths = member_paths_at_offset(
    be.source_value->type,
    loc->first + to_constant_int2t(be.source_offset).value,
    loc->second,
    ns,
    true);
  for (const std::string &path : paths)
    get_value_set_rec_cached(be.source_value, dest, path, original_type);
  return !paths.empty();
}

void value_sett::get_byte_extract_value_set(
  const byte_extract2t &be,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type) const
{
  /* The suffix names a member of the extract's type. A pointer source, such
   * as the one Kani's NonNull::new_unchecked reads as a NonNull (#10889), has
   * no member to append it to: a member that covers the pointer's bytes is
   * the pointer itself. */
  if (
    !suffix.empty() && is_pointer_type(be.source_value) &&
    is_constant_int2t(be.source_offset))
  {
    const auto loc = suffix_location(be.type, suffix, ns);
    if (
      loc && is_pointer_type(loc->second) &&
      loc->first + to_constant_int2t(be.source_offset).value == 0)
    {
      get_value_set_rec_cached(be.source_value, dest, "", original_type);
      return;
    }
  }

  if (get_reshaped_aggregate_value_set(be, dest, suffix, original_type))
    return;

  // This is cropping up when one assigns, for example, a pointer into a
  // byte array. The lhs gets portions of the pointer, bitcasted and then
  // byte extracted on the lhs. Thus, we need to blast through the byte
  // extract.
  get_value_set_rec_cached(be.source_value, dest, suffix, original_type);

  /* A pointer read out of an aggregate at a member's offset, as Kani does
   * for DynMetadata (#10889), is keyed under that member's path, which the
   * lookup above does not spell. */
  const bool offset_known = is_constant_int2t(be.source_offset);
  for (const std::string &path : offset_paths(
         be.source_value->type,
         offset_known ? to_constant_int2t(be.source_offset).value : 0,
         offset_known,
         be.type,
         ns))
    get_value_set_rec_cached(
      be.source_value, dest, path + suffix, original_type);

  /* A store of an aggregate into a byte buffer extracts each byte from a cast
   * of the whole to one integer (#13564). The byte may be part of any address
   * that covers it. */
  expr2tc whole = be.source_value;
  while (is_bitcast2t(whole))
    whole = to_bitcast2t(whole).from;
  if (whole == be.source_value || is_scalar_type(whole) || !offset_known)
    return;
  const BigInt offset = to_constant_int2t(be.source_offset).value;
  const BigInt first = offset + 1 - config.ansi_c.pointer_width() / 8;
  for (const std::string &path : address_paths(whole->type, first, offset, ns))
    get_value_set_rec_cached(whole, dest, path + suffix, original_type);
}

/* Where the bytes land in the updated value is not tracked, so each object
 * joins with an unknown offset. A struct's or an array's pointers are kept
 * under its member paths, which are walked as carry() walks them. */
void value_sett::get_written_bytes_value_set(
  const expr2tc &value,
  const type2tc &type,
  const std::string &suffix,
  object_mapt &dest,
  const type2tc &original_type) const
{
  const type2tc t = is_symbol_type(type) ? ns.follow(type) : type;
  if (is_struct_type(t) || is_union_type(t))
  {
    const std::vector<type2tc> members = struct_union_members(t);
    const std::vector<irep_idt> names = struct_union_member_names(t);
    for (std::size_t i = 0; i < members.size(); ++i)
      get_written_bytes_value_set(
        value,
        members[i],
        suffix + "." + names[i].as_string(),
        dest,
        original_type);
    return;
  }
  if (is_array_type(t))
  {
    get_written_bytes_value_set(
      value, to_array_type(t).subtype, suffix + "[]", dest, original_type);
    return;
  }

  object_mapt written;
  get_value_set_rec_cached(value, written, suffix, original_type);
  for (const auto &it : written)
  {
    objectt object = it.second;
    object.offset_is_set = false;
    object.offset_alignment = 1;
    insert(dest, it.first, object);
  }
}

void value_sett::get_byte_stitching_value_set(
  const expr2tc &expr,
  object_mapt &dest,
  const std::string &suffix,
  const type2tc &original_type) const
{
  if (is_concat2t(expr))
  {
    const concat2t &ref = to_concat2t(expr);
    get_byte_stitching_value_set(ref.side_1, dest, suffix, original_type);
    get_byte_stitching_value_set(ref.side_2, dest, suffix, original_type);

    /* A pointer rebuilt from exactly the bytes of a pointer member, as Kani
     * reads a &str out of a static allocation (#12633), is keyed under that
     * member's path. */
    if (
      suffix.empty() &&
      expr->type->get_width() == config.ansi_c.pointer_width())
      if (const auto bytes = stitched_bytes(expr))
        for (const std::string &path : member_paths_at_offset(
               bytes->first->type,
               bytes->second,
               pointer_type2tc(get_empty_type()),
               ns,
               true))
          get_value_set_rec_cached(bytes->first, dest, path, original_type);
    return;
  }

  if (is_lshr2t(expr))
  {
    const lshr2t &ref = to_lshr2t(expr);
    get_byte_stitching_value_set(ref.side_1, dest, suffix, original_type);
    return;
  }

  if (is_byte_extract2t(expr))
  {
    const byte_extract2t &ref = to_byte_extract2t(expr);
    // XXX XXX XXX this knackers offsets
    get_value_set_rec_cached(ref.source_value, dest, suffix, original_type);
    return;
  }

  get_value_set_rec_cached(expr, dest, suffix, original_type);
}

void value_sett::get_reference_set(
  const expr2tc &expr,
  value_setst::valuest &dest) const
{
  // Fetch all the symbols expr refers to into this object map.
  object_mapt object_map;
  get_reference_set(expr, object_map);

  // Then convert to expressions into the destination list.
  for (object_mapt::const_iterator it = object_map.begin();
       it != object_map.end();
       ++it)
    dest.push_back(to_expr(it));
}

void value_sett::get_reference_set_rec(const expr2tc &expr, object_mapt &dest)
  const
{
  if (
    is_symbol2t(expr) || is_dynamic_object2t(expr) ||
    is_constant_string2t(expr) || is_constant_array2t(expr))
  {
    // Any symbol we refer to, store into the destination object map.
    // Given that this is a simple symbol, we can be sure that the offset to
    // it is zero.
    objectt obj(true, 0);

    if (is_symbol2t(expr))
    {
      const symbolt *sym = ns.lookup(to_symbol2t(expr).thename);
      if (sym != nullptr)
      {
        const irept &a = sym->get_type().find("alignment");
        if (a.is_not_nil())
        {
          assert(a.is_constant());
          irep_idt v = static_cast<const exprt &>(a).value();
          BigInt V = binary2integer(v.as_string(), false);
          assert(V.is_positive());
          assert(V <= UINT_MAX);
          obj.offset_alignment = V.to_uint64();
        }
      }
    }

    insert(dest, expr, obj);
    return;
  }

  if (is_dereference2t(expr))
  {
    // The set of variables referred to here are the set of things the operand
    // may point at. So, find its value set, and return that.
    const dereference2t &deref = to_dereference2t(expr);
    get_value_set_rec_cached(deref.value, dest, "", deref.type);
    return;
  }

  if (is_index2t(expr))
  {
    // This index may be dereferencing a pointer. So, get the reference set of
    // the source value, and store a reference to all those things.
    const index2t &index = to_index2t(expr);

    /* Vectors index like arrays; assign_rec below already admits both (#7907).
     */
    assert(is_array_or_vector_type(index.source_value));

    // Compute the offset introduced by this index.
    BigInt index_offset;
    bool has_const_index_offset = false;
    try
    {
      /* We put some effort into determining whether the offset is constant
       * since during symex many are and if they are overlooked we end up
       * building huge if-then-else chains in all the
       * dereference::construct_*_dyn_*_offset() methods. */
      expr2tc idx = index.index;
      simplify(idx);
      if (is_constant_int2t(idx))
      {
        index_offset =
          to_constant_int2t(idx).value * type_byte_size(index.type);
        has_const_index_offset = true;
      }
    }
    catch (const array_type2t::dyn_sized_array_excp &e)
    {
      // Not a constant index offset then.
    }

    object_mapt array_references;
    get_reference_set(index.source_value, array_references);

    for (const auto &a_it : array_references)
    {
      expr2tc object = object_numbering[a_it.first];

      if (is_unknown2t(object))
      {
        // Once an unknown, always an unknown.
        expr2tc unknown = unknown2tc(expr->type);
        insert(dest, unknown, BigInt(0));
      }
      else
      {
        // Whatever the base object is, apply the offset represented by this
        // index expression.
        objectt o = a_it.second;
        // The pointer stays in this array under pointer arithmetic (C11
        // 6.5.6p8), whether the index is known yet or not (#10063).
        record_array_member(
          o,
          object,
          index.source_value->type,
          type_byte_size_default(index.type, 1));

        if (has_const_index_offset && index_offset == 0)
        {
          ;
        }
        else if (has_const_index_offset && o.offset_is_set)
        {
          /* Compose rather than require the base offset to be zero: `&s.v[1]`
           * arrives with the member's offset already set, and abandoning it
           * here left the descriptor with no offset for R31's walk to spell
           * back out, so the race through it was pruned (R33). The member arm
           * below already composes this way. */
          o.offset += index_offset;
        }
        else
        {
          // Non constant offset -- work out what the lowest alignment is.
          // Fetch the type size of the array index element.
          BigInt m = type_byte_size_default(index.type, 1);

          // This index operation, whatever the offset, will always multiply
          // by the size of the element type.
          uint64_t index_align = m.to_uint64();

          // Extract an offset from the old offset if set, otherwise the
          // alignment field.
          uint64_t old_align = (o.offset_is_set)
                                 ? offset2align(object, o.offset)
                                 : o.offset_alignment;

          o.offset_alignment = std::min(index_align, old_align);
          o.offset_is_set = false;
        }

        insert(dest, object, o);
      }
    }

    return;
  }

  if (is_member2t(expr))
  {
    // The set of things referred to here are all the things the struct source
    // value may refer to, plus an additional member operation. So, fetch that
    // reference set, and add the relevant offset to the offset expr.
    const member2t &memb = to_member2t(expr);
    BigInt offset_in_bytes;

    if (is_union_type(memb.source_value->type))
      offset_in_bytes = BigInt(0);
    else
      offset_in_bytes = member_offset(memb.source_value->type, memb.member);

    object_mapt struct_references;
    get_reference_set(memb.source_value, struct_references);

    for (const auto &it : struct_references)
    {
      expr2tc object = object_numbering[it.first];

      // An unknown or null base is /always/ unknown or null.
      if (
        is_unknown2t(object) || is_null_object2t(object) ||
        (is_typecast2t(object) && is_null_object2t(to_typecast2t(object).from)))
      {
        expr2tc unknown = unknown2tc(memb.type);
        insert(dest, unknown, BigInt(0));
      }
      else
      {
        objectt o = it.second;

        // XXX -- in terms of alignment, I believe this doesn't require
        // anything, as we're constructing an expression that takes account
        // of this. Also the same for references to indexes?
        if (o.offset_is_set)
          o.offset += offset_in_bytes;

        insert(dest, object, o);
      }
    }

    return;
  }

  if (is_if2t(expr))
  {
    // This if expr couldn't be simplified out; take the reference set of each
    // side.
    const if2t &anif = to_if2t(expr);
    get_reference_set_rec(anif.true_value, dest);
    get_reference_set_rec(anif.false_value, dest);
    return;
  }

  if (is_typecast2t(expr))
  {
    // Blast straight through typecasts.
    const typecast2t &cast = to_typecast2t(expr);
    get_reference_set_rec(cast.from, dest);
    return;
  }

  if (is_bitcast2t(expr))
  {
    // Blast straight through typecasts.
    const bitcast2t &cast = to_bitcast2t(expr);
    get_reference_set_rec(cast.from, dest);
    return;
  }

  if (is_byte_extract2t(expr))
  {
    // Address of byte extracts can refer to the object that is being extracted
    // from.
    const byte_extract2t &extract = to_byte_extract2t(expr);

    // This may or may not have a constant offset
    objectt o =
      (is_constant_int2t(extract.source_offset))
        ? objectt(true, to_constant_int2t(extract.source_offset).value)
        // Unclear what to do about alignments; default to nothing.
        : objectt(false, 1);

    insert(dest, extract.source_value, o);
    return;
  }

  if (is_concat2t(expr))
  {
    const concat2t &concat = to_concat2t(expr);
    get_reference_set_rec(concat.side_1, dest);
    get_reference_set_rec(concat.side_2, dest);
    return;
  }

  // If we didn't recognize the expression, then we have no idea what this
  // refers to, so store an unknown expr.
  log_debug(
    "value-set",
    "unknown expr {} of type {} -> inserting unknown reference",
    get_expr_id(expr),
    get_type_id(expr->type));
  expr2tc unknown = unknown2tc(expr->type);
  insert(dest, unknown, BigInt(0));
}

/// is_subclass_of is struct-only -- it casts both operands with to_struct_type
/// -- and inheritance has no union analogue, so a union pair that is not
/// base_type_eq is simply incompatible.
static bool is_related_struct(
  const type2tc &lhs_type,
  const type2tc &rhs_type,
  const namespacet &ns)
{
  return is_struct_type(lhs_type) && is_struct_type(rhs_type) &&
         is_subclass_of(lhs_type, rhs_type, ns);
}

/* Whether `type` can transitively hold a pointer. Conservative on symbol types,
 * whose definition is not resolved here: reporting "may hold a pointer" only
 * costs the walk that would have happened anyway. */
static bool
type_has_pointer(const type2tc &type, std::unordered_set<const type2t *> &seen)
{
  if (is_nil_type(type))
    return false;

  /* A tag left unresolved has no members to inspect here. */
  if (is_symbol_type(type) || is_cpp_name_type(type))
    return true;

  if (is_pointer_type(type))
    return true;

  /* An address round-trips through any integer at least as wide as a pointer
   * (C11 7.20.1.4), and value_sett records the provenance on such a member --
   * so a struct of them is not pointer-free for this purpose. */
  if (is_unsignedbv_type(type) || is_signedbv_type(type))
    return type->get_width() >= config.ansi_c.pointer_width();

  if (is_array_type(type))
    return type_has_pointer(to_array_type(type).subtype, seen);

  if (is_vector_type(type))
    return type_has_pointer(to_vector_type(type).subtype, seen);

  if (!is_struct_type(type) && !is_union_type(type))
    return false;

  /* A struct reaches itself only through a pointer, which returns above; the
   * visited set guards against a malformed type graph rather than valid C. */
  if (!seen.insert(type.get()).second)
    return false;

  const std::vector<type2tc> &members = is_struct_type(type)
                                          ? to_struct_type(type).members
                                          : to_union_type(type).members;
  for (const type2tc &member : members)
    if (type_has_pointer(member, seen))
      return true;

  return false;
}

static bool type_has_pointer(const type2tc &type)
{
  std::unordered_set<const type2t *> seen;
  return type_has_pointer(type, seen);
}

bool value_sett::ignores_assignment_to(const type2tc &lhs_type)
{
  const type2tc *t = &lhs_type;
  while (is_array_type(*t))
    t = &to_array_type(*t).subtype;
  return (is_struct_type(*t) || is_union_type(*t)) && !type_has_pointer(*t);
}

void value_sett::assign_struct_union(
  const expr2tc &lhs,
  const expr2tc &rhs,
  const type2tc &lhs_type,
  bool add_to_sets)
{
  /* Nothing in a pointer-free aggregate can point anywhere, so the walk
   * below would only create empty entries -- O(members) per assignment,
   * which made wide structs quadratic in symex (#7521). An absent entry
   * reads back as an empty one (get_symbol_value_set). */
  if (!type_has_pointer(lhs_type))
    return;

  /* Types do not agree (different kind, or same kind but structurally
   * incompatible). The latter happens when a single translation unit ends
   * up with two declarations of the same struct tag that differ in members
   * - e.g. glibc's `struct tm` (with `__tm_gmtoff`/`__tm_zone`) versus
   * ESBMC's operational `time.h` (`tm_gmtoff`/`tm_zone`) - or for
   * dereferences like:
   *
   *   struct S { int x; } a;
   *   int b;
   *   a = *(struct S *)&b;
   *
   * which build_reference_to() reports as a dereference_failure. For
   * value-set tracking we simply drop the assignment.
   */
  if (lhs_type->type_id != rhs->type->type_id)
    return;
  const bool rhs_concrete = !is_unknown2t(rhs) && !is_invalid2t(rhs);
  if (
    rhs_concrete && !base_type_eq(rhs->type, lhs_type, ns) &&
    !is_related_struct(lhs_type, rhs->type, ns))
    return;

  // Assign the values of all members of the rhs thing to the lhs. It's
  // sort-of-valid for the right hand side to be a superclass of the subclass,
  // in which case there are some fields not common between them, so we
  // iterate over the superclasses members.
  const std::vector<type2tc> &members = struct_union_members(rhs->type);
  const std::vector<irep_idt> &member_names =
    struct_union_member_names(rhs->type);

  for (size_t i = 0; i < members.size(); i++)
  {
    const type2tc &subtype = members[i];
    const irep_idt &name = member_names[i];

    // ignore methods
    if (is_code_type(subtype))
      continue;

    // The rhs may carry a member that the lhs type does not have — e.g. a
    // class-specific vtable-pointer component present in only one of two
    // structurally-related struct declarations (a subclass/superclass pair,
    // or the same tag declared across translation units). There is no
    // storage on the lhs to assign into, so skip it rather than building an
    // ill-formed member access (which trips a member2t component-lookup
    // assertion and, in release builds, yields a malformed expression).
    if (!struct_union_get_component_number(lhs_type, name).has_value())
      continue;

    expr2tc lhs_member = member2tc(subtype, lhs, name);

    expr2tc rhs_member;
    if (is_unknown2t(rhs))
    {
      rhs_member = unknown2tc(subtype);
    }
    else if (is_invalid2t(rhs))
    {
      rhs_member = invalid2tc(subtype);
    }
    else
    {
      expr2tc rhs_member = make_member(rhs, name);
      // make_member declines when the component does not resolve in the
      // source's type; the may-points-to set widens rather than aborts.
      if (is_nil_expr(rhs_member))
        rhs_member = unknown2tc(subtype);

      // XXX -- shouldn't this be one level of indentation up?
      assign(lhs_member, rhs_member, add_to_sets);
    }
  }
}

void value_sett::assign(
  const expr2tc &lhs,
  const expr2tc &rhs,
  bool add_to_sets)
{
  // Assignment interpretation.

  if (is_if2t(rhs))
  {
    // If the rhs could be either side of this if, perform the assignment of
    // either side. In case it refers to itself, assign to a temporary first,
    // then assign back.
    const if2t &ifref = to_if2t(rhs);

    // Build a sym specific to this type. Give l1 number to guard against
    // recursively entering this code path
    expr2tc xchg_sym = symbol2tc(
      lhs->type, xchg_name, symbol_renaming_level::level1, xchg_num++, 0, 0, 0);

    assign(xchg_sym, ifref.true_value, false);
    assign(xchg_sym, ifref.false_value, true);
    assign(lhs, xchg_sym, add_to_sets);

    // An aggregate temporary is stored per member, keyed by its identifier
    // plus a suffix such as ".next" or "[]", so erasing the bare name would
    // leave those entries behind. Each temporary has a fresh number, so they
    // would pile up in every later state.
    const std::string xchg_id = to_symbol2t(xchg_sym).get_symbol_name();
    if (
      is_struct_type(lhs->type) || is_union_type(lhs->type) ||
      is_array_type(lhs->type))
    {
      std::vector<irep_idt> keys;
      for (const auto &[key, entry] : values)
        if (entry.identifier == xchg_id)
          keys.push_back(key);
      for (const irep_idt &key : keys)
        values.erase(key);
    }
    else
      erase(xchg_id);
    return;
  }

  // Symbol (template) types have no concrete memory layout; skip silently.
  if (is_symbol_type(lhs))
    return;
  const type2tc &lhs_type = lhs->type;

  if (is_struct_type(lhs_type) || is_union_type(lhs_type))
  {
    assign_struct_union(lhs, rhs, lhs_type, add_to_sets);
    return;
  }

  if (is_array_type(lhs_type))
  {
    const array_type2t &arr_type = to_array_type(lhs_type);
    expr2tc unknown = unknown2tc(
      arr_type.array_size ? arr_type.array_size->type : index_type2());
    expr2tc lhs_index = index2tc(arr_type.subtype, lhs, unknown);

    if (is_unknown2t(rhs) || is_invalid2t(rhs))
    {
      // Assign an unknown subtype value to the array's (unknown) index.
      expr2tc unknown_field = unknown2tc(arr_type.subtype);
      assign(lhs_index, unknown_field, add_to_sets);
    }
    else
    {
      assert(base_type_eq(rhs->type, lhs_type, ns));

      if (is_constant_array_of2t(rhs))
      {
        assign(lhs_index, to_constant_array_of2t(rhs).initializer, add_to_sets);
      }
      else if (is_constant_array2t(rhs) || is_constant_expr(rhs))
      {
        rhs->foreach_operand(
          [this, &add_to_sets, &lhs_index](const expr2tc &e) {
            assign(lhs_index, e, add_to_sets);
            add_to_sets = true;
          });
      }
      else if (is_with2t(rhs))
      {
        const with2t &with = to_with2t(rhs);

        expr2tc unknown = unknown2tc(index_type2());
        expr2tc idx = index2tc(arr_type.subtype, with.source_value, unknown);

        assign(lhs_index, idx, add_to_sets);
        assign(lhs_index, with.update_value, true);
      }
      else
      {
        expr2tc rhs_idx = index2tc(arr_type.subtype, rhs, unknown);
        assign(lhs_index, rhs_idx, true);
      }
    }
    return;
  }

  // basic type
  object_mapt values_rhs;
  get_value_set(rhs, values_rhs);
  assign_rec(lhs, values_rhs, "", add_to_sets);
}

void value_sett::do_free(const expr2tc &op)
{
  // op must be a pointer
  assert(is_pointer_type(op));

  // find out what it points to
  object_mapt value_set;
  get_value_set(op, value_set);

  // find out which *instances* interest us
  expr_sett to_mark;

  for (const auto &it : value_set)
  {
    const expr2tc &object = object_numbering[it.first];

    if (is_dynamic_object2t(object))
    {
      const dynamic_object2t &dynamic_object = to_dynamic_object2t(object);

      if (!dynamic_object.invalid)
      {
        to_mark.insert(dynamic_object.instance);
      }
    }
  }

  // mark these as 'may be invalid' — only a changed record is
  // rewritten, so untouched entries keep their structural sharing.
  std::vector<std::pair<irep_idt, entryt>> changed_entries;
  for (const auto &value : values)
  {
    object_mapt new_object_map;

    bool changed = false;

    for (object_mapt::const_iterator o_it = value.second.object_map.begin();
         o_it != value.second.object_map.end();
         ++o_it)
    {
      const expr2tc &object = object_numbering[o_it->first];

      if (is_dynamic_object2t(object))
      {
        const expr2tc &instance = to_dynamic_object2t(object).instance;

        if (to_mark.count(instance) == 0)
          set(new_object_map, o_it);
        else
        {
          // adjust
          objectt o = o_it->second;
          dynamic_object2t new_dyn = to_dynamic_object2t(object); // copy
          new_dyn.invalid = false;
          new_dyn.unknown = true;
          insert(new_object_map, dynamic_object2tc(std::move(new_dyn)), o);
          changed = true;
        }
      }
      else
        set(new_object_map, o_it);
    }

    if (changed)
    {
      entryt upd = value.second;
      upd.object_map = std::move(new_object_map);
      changed_entries.emplace_back(value.first, std::move(upd));
    }
  }
  for (auto &kv : changed_entries)
    values.set(kv.first, std::move(kv.second));
}

void value_sett::assign_rec(
  const expr2tc &lhs,
  const object_mapt &values_rhs,
  const std::string &suffix,
  bool add_to_sets)
{
  if (is_symbol2t(lhs))
  {
    std::string identifier = to_symbol2t(lhs).get_symbol_name();

    update_object_map(entryt(identifier, suffix), values_rhs, add_to_sets);
  }
  else if (is_dynamic_object2t(lhs))
  {
    const dynamic_object2t &dynamic_object = to_dynamic_object2t(lhs);

    if (is_unknown2t(dynamic_object.instance))
      return; // We're assigning to something unknown. Not much we can do.
    assert(is_constant_int2t(dynamic_object.instance));
    unsigned int idnum =
      to_constant_int2t(dynamic_object.instance).value.to_uint64();
    const std::string name = "value_set::dynamic_object" + i2string(idnum);

    update_object_map(entryt(name, suffix), values_rhs, true);
  }
  else if (is_dereference2t(lhs))
  {
    object_mapt reference_set;
    get_reference_set(lhs, reference_set);

    if (reference_set.size() != 1)
      add_to_sets = true;

    for (const auto &it : reference_set)
    {
      const expr2tc obj = object_numbering[it.first];

      if (!is_unknown2t(obj) && !is_invalid2t(obj))
        assign_rec(obj, values_rhs, suffix, add_to_sets);
    }
  }
  else if (is_index2t(lhs))
  {
    assert(
      is_array_type(to_index2t(lhs).source_value) ||
      is_vector_type(to_index2t(lhs).source_value) ||
      is_dynamic_object2t(to_index2t(lhs).source_value));

    assign_rec(to_index2t(lhs).source_value, values_rhs, "[]" + suffix, true);
  }
  else if (is_member2t(lhs))
  {
    type2tc tmp;
    const member2t &member = to_member2t(lhs);
    const std::string &component_name = member.member.as_string();

    // Might travel through a dereference, in which case type resolving is
    // required
    const type2tc *ourtype = &member.source_value->type;
    if (is_symbol_type(*ourtype))
    {
      tmp = ns.follow(*ourtype);
      ourtype = &tmp;
    }

    assert(
      is_struct_type(*ourtype) || is_union_type(*ourtype) ||
      is_dynamic_object2t(member.source_value));

    assign_rec(
      to_member2t(lhs).source_value,
      values_rhs,
      "." + component_name + suffix,
      add_to_sets);
  }
  else if (
    is_constant_string2t(lhs) || is_null_object2t(lhs) ||
    is_valid_object2t(lhs) || is_deallocated_obj2t(lhs) ||
    is_dynamic_size2t(lhs) || is_constant_array2t(lhs))
  {
    // Ignored
  }
  else if (is_invalid2t(lhs))
  {
    // Assigning an invalid object, not much we can do
    return;
  }
  else if (is_typecast2t(lhs))
  {
    assign_rec(to_typecast2t(lhs).from, values_rhs, suffix, add_to_sets);
  }
  else if (is_byte_extract2t(lhs))
  {
    assign_rec(to_byte_extract2t(lhs).source_value, values_rhs, suffix, true);
  }
  else if (is_if2t(lhs))
  {
    // A conditional assignment target: which arm receives the value is not
    // known here, so update both weakly. Killing either would drop a value the
    // other branch can still hold. Without this the whole analysis aborts, so
    // every consumer loses its points-to data on any program that lowers an
    // assignment this way (github #6610).
    assign_rec(to_if2t(lhs).true_value, values_rhs, suffix, true);
    assign_rec(to_if2t(lhs).false_value, values_rhs, suffix, true);
  }
  else
  {
    log_error("[VSA] assign NYI: `{}'", get_expr_id(lhs));
    lhs->dump();
    throw vsa_not_implemented_exception();
  }
}

void value_sett::do_function_call(
  const symbolt &symbol,
  const std::vector<expr2tc> &arguments)
{
  // The symbol stores its type as IREP2 natively (Part I); read it directly
  // rather than back-migrating the legacy cache and re-migrating it.
  const code_type2t &migrated_type = to_code_type(symbol.get_type2());

  const std::vector<type2tc> &argument_types = migrated_type.arguments;
  const std::vector<irep_idt> &argument_names = migrated_type.argument_names;

  // these first need to be assigned to dummy, temporary arguments
  // and only thereafter to the actuals, in order
  // to avoid overwriting actuals that are needed for recursive
  // calls

  for (unsigned i = 0; i < arguments.size(); i++)
  {
    const std::string identifier = "value_set::dummy_arg_" + i2string(i);
    add_var(identifier, "");

    expr2tc dummy_lhs;
    expr2tc tmp_arg = arguments[i];
    if (is_nil_expr(tmp_arg))
    {
      // As a workaround for the "--function" option, which feeds "nil"
      // arguments in here, take the expected function argument type rather
      // than the type from the argument.
      tmp_arg = unknown2tc(argument_types[i]);
      dummy_lhs = symbol2tc(argument_types[i], identifier);
    }
    else
    {
      dummy_lhs = symbol2tc(arguments[i]->type, identifier);
    }

    assign(dummy_lhs, tmp_arg, true);
  }

  // now assign to 'actual actuals'

  unsigned i = 0;

  std::vector<type2tc>::const_iterator it2 = argument_types.begin();
  for (std::vector<irep_idt>::const_iterator it = argument_names.begin();
       it != argument_names.end();
       ++it, ++it2)
  {
    const std::string &identifier = it->as_string();
    if (identifier == "")
      continue;

    add_var(identifier, "");

    expr2tc v_expr = symbol2tc(*it2, "value_set::dummy_arg_" + i2string(i));

    expr2tc actual_lhs = symbol2tc(*it2, identifier);
    assign(actual_lhs, v_expr, true);
    i++;
  }

  // And now delete the value set dummy args. They're going to end up
  // accumulating values from each function call that is made, which is a
  // bad plan.
  for (unsigned i = 0; i < arguments.size(); i++)
  {
    del_var("value_set::dummy_arg_" + i2string(i), "");
  }
}

void value_sett::do_end_function(const expr2tc &lhs)
{
  if (is_nil_expr(lhs))
    return;

  expr2tc rhs = symbol2tc(lhs->type, irep_idt("value_set::return_value"));

  assign(lhs, rhs);
}

void value_sett::apply_code(const expr2tc &code)
{
  if (is_code_block2t(code))
  {
    const code_block2t &ref = to_code_block2t(code);
    for (auto const &it : ref.operands)
      apply_code(it);
  }
  else if (is_code_assign2t(code))
  {
    const code_assign2t &ref = to_code_assign2t(code);
    assign(ref.target, ref.source);
  }
  else if (is_code_decl2t(code))
  {
    const code_decl2t &ref = to_code_decl2t(code);
    expr2tc sym = symbol2tc(ref.type, ref.value);
    expr2tc invalid = invalid2tc(ref.type);
    assign(sym, invalid);
  }
  else if (is_code_expression2t(code))
  {
    // can be ignored, we don't expect sideeffects here
  }
  else if (is_code_free2t(code))
  {
    // this may kill a valid bit
    const code_free2t &ref = to_code_free2t(code);
    do_free(ref.operand);
  }
  else if (is_code_printf2t(code))
  {
    // doesn't do anything
  }
  else if (is_code_return2t(code))
  {
    // this is turned into an assignment
    const code_return2t &ref = to_code_return2t(code);
    if (!is_nil_expr(ref.operand))
    {
      expr2tc sym = symbol2tc(ref.operand->type, "value_set::return_value");
      assign(sym, ref.operand);
    }
  }
  else if (is_code_asm2t(code))
  {
    // Ignore assembly. No idea why it isn't preprocessed out anyway.
  }
  else if (is_code_cpp_delete2t(code) || is_code_cpp_del_array2t(code))
  {
    // Ignore these too
  }
  else
  {
    std::ostringstream str;
    str << code << "\nvalue_sett: unexpected statement";
    throw vsa_not_implemented_exception();
  }
}

expr2tc
value_sett::make_member(const expr2tc &src, const irep_idt &component_name)
{
  const type2tc &type = src->type;
  assert(is_struct_type(type) || is_union_type(type));

  const std::vector<type2tc> &members = struct_union_members(type);

  if (is_constant_struct2t(src))
  {
    // A literal shorter than its own type, or a component the type does not
    // describe, is not this analysis's to guess at: report "cannot tell" and
    // let the caller widen to unknown. `.value()` here threw
    // bad_optional_access instead (docs/roadmap/scope-clang-cpp-irep2.md §7.4).
    const std::optional<unsigned int> no =
      struct_union_get_component_number(type, component_name);
    const constant_struct2t &lit = to_constant_struct2t(src);
    if (!no.has_value() || *no >= lit.datatype_members.size())
      return expr2tc();
    return lit.datatype_members[*no];
  }
  if (is_constant_union2t(src))
  {
    const constant_union2t &un = to_constant_union2t(src);
    if (un.init_field == component_name && !un.datatype_members.empty())
      return un.datatype_members[0];
  }
  if (is_with2t(src))
  {
    const with2t &with = to_with2t(src);
    assert(is_constant_string2t(with.update_field));
    const constant_string2t &memb_name =
      to_constant_string2t(with.update_field);

    if (component_name == memb_name.value)
      // yes! just take op2
      return with.update_value;

    // no! do this recursively
    return make_member(with.source_value, component_name);
  }
  else if (is_typecast2t(src))
  {
    // push through typecast
    return make_member(to_typecast2t(src).from, component_name);
  }

  // give up
  const std::optional<unsigned int> no =
    struct_union_get_component_number(type, component_name);
  if (!no.has_value())
    return expr2tc();

  const type2tc &subtype = members[*no];
  expr2tc memb = member2tc(subtype, src, component_name);
  return memb;
}

void value_sett::dump() const
{
  std::ostringstream oss;
  output(oss);
  log_status("{}", oss.str());
}

void value_sett::obj_numbering_ref(unsigned int num)
{
  obj_numbering_refset[num]++;
}

void value_sett::obj_numbering_deref(unsigned int num)
{
  unsigned int refcount = --obj_numbering_refset[num];
  if (refcount == 0)
  {
    object_numbering.erase(num);
    obj_numbering_refset.erase(num);
  }
}

void value_sett::record_generation(
  const expr2tc &sym,
  const expr2tc &generation)
{
  if (
    !is_bv_type(sym) || sym->type->get_width() < config.ansi_c.pointer_width())
    return;

  const entryt *current = values.find(to_symbol2t(sym).get_symbol_name());
  if (current == nullptr)
    return;

  const object_mapt &objects = current->object_map;
  if (std::all_of(objects.begin(), objects.end(), [](const auto &o) {
        const expr2tc &object = object_numbering[o.first];
        return is_unknown2t(object) || is_invalid2t(object);
      }))
    return;

  const std::string name = to_symbol2t(generation).get_symbol_name();
  entryt entry(name, "");
  entry.object_map = objects;
  values.set(name, std::move(entry));
}

void value_sett::carry(
  const std::string &id,
  const type2tc &type,
  const std::string &suffix)
{
  const type2tc t = is_symbol_type(type) ? ns.follow(type) : type;
  if (is_struct_type(t) || is_union_type(t))
  {
    const std::vector<type2tc> members = struct_union_members(t);
    const std::vector<irep_idt> names = struct_union_member_names(t);
    for (std::size_t i = 0; i < members.size(); ++i)
      carry(id, members[i], suffix + "." + names[i].as_string());
  }
  else if (is_array_type(t))
    carry(id, to_array_type(t).subtype, suffix + "[]");
  else if (
    is_bv_type(t) || is_vector_type(t) ||
    (is_pointer_type(t) && suffix.find("[]") != std::string::npos))
    carried.insert(id + suffix);
}

void value_sett::erase_object(
  const std::string &id,
  const type2tc &type,
  const std::string &suffix)
{
  del_var(id, suffix);
  const type2tc t = is_symbol_type(type) ? ns.follow(type) : type;
  if (is_struct_type(t) || is_union_type(t))
  {
    const std::vector<type2tc> members = struct_union_members(t);
    const std::vector<irep_idt> names = struct_union_member_names(t);
    for (std::size_t i = 0; i < members.size(); ++i)
      erase_object(id, members[i], suffix + "." + names[i].as_string());
  }
  else if (is_array_type(t))
    erase_object(id, to_array_type(t).subtype, suffix + "[]");
}
