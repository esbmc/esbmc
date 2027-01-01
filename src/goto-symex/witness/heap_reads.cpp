#include <algorithm>
#include <deque>
#include <goto-symex/witness/heap_reads.h>
#include <irep2/irep2_utils.h>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <util/base/prefix.h>

namespace
{
/// An element of an array, a byte of a scalar or a member of a struct, by its
/// position.
struct selectort
{
  enum kindt
  {
    element,
    byte,
    member
  } kind;
  uint64_t position;

  bool operator<(const selectort &o) const
  {
    return std::tie(kind, position) < std::tie(o.kind, o.position);
  }
  bool operator==(const selectort &o) const
  {
    return kind == o.kind && position == o.position;
  }
};

/// Which part of a value is read, the outermost selector last.
using patht = std::vector<selectort>;

/// The number of bytes in a scalar; 0 for any other type.
unsigned scalar_bytes(const type2tc &type)
{
  if (!is_bv_type(type) && !is_floatbv_type(type) && !is_pointer_type(type))
    return 0;
  return type->get_width() % 8 ? 0 : type->get_width() / 8;
}

selectort member_selector(const type2tc &type, const irep_idt &name)
{
  return {selectort::member, *struct_union_get_component_number(type, name)};
}

expr2tc select(const expr2tc &source, const selectort &selector)
{
  if (selector.kind == selectort::member)
  {
    const struct_type2t &type = to_struct_type(source->type);
    return member2tc(
      type.members[selector.position],
      source,
      type.member_names[selector.position]);
  }
  const expr2tc position = gen_ulong(selector.position);
  if (selector.kind == selectort::byte)
    return byte_extract2tc(get_uint8_type(), source, position, false);
  return index2tc(to_array_type(source->type).subtype, source, position);
}

/// Walks the equation back from the conditions of the run to the values they
/// depend on in the model. An arm not taken, or an element other than the one
/// selected, is not a dependence.
class heap_readst
{
public:
  heap_readst(const symex_target_equationt &target, smt_convt &smt_conv)
    : smt_conv(smt_conv)
  {
    for (const auto &step : target.SSA_steps)
      if (step.is_assignment() && !step.ignore)
        definitions.emplace(to_symbol2t(step.lhs).get_symbol_name(), &step.rhs);
    for (const auto &step : target.SSA_steps)
    {
      if (
        step.ignore || !(step.is_assume() || step.is_assert()) ||
        !smt_conv.l_get(step.guard).is_true())
        continue;
      visit(step.guard, {});
      visit(step.cond, {});
    }
  }

  std::vector<expr2tc> collect()
  {
    while (!pending.empty())
    {
      const auto [definition, path] = std::move(pending.front());
      pending.pop_front();
      visit(*definition, path);
    }

    merge_bytes();
    std::vector<expr2tc> result;
    const keyt *last = nullptr;
    for (const auto &[key, expr] : reads)
    {
      // An object read whole covers its parts, which sort right after it.
      if (last && covers(*last, key))
        continue;
      last = &key;
      result.push_back(expr);
    }
    return result;
  }

private:
  /// An object and the selectors applied to it, the innermost first.
  using keyt = std::pair<std::string, patht>;
  /// The name of a symbol and what defines it; null if nothing does.
  using symbolt = std::pair<irep_idt, const expr2tc *>;

  smt_convt &smt_conv;
  std::unordered_map<std::string, const expr2tc *> definitions;
  std::unordered_map<expr2tc, symbolt, irep2_hash> symbols;
  std::deque<std::pair<const expr2tc *, patht>> pending;
  std::set<std::pair<irep_idt, patht>> seen;
  std::map<keyt, expr2tc> reads;
  std::unordered_set<expr2tc, irep2_hash> read_whole;
  /// Under a quantifier the model has no single value for an index.
  bool quantified = false;

  static bool covers(const keyt &whole, const keyt &part)
  {
    return whole.first == part.first &&
           whole.second.size() <= part.second.size() &&
           std::equal(
             whole.second.begin(), whole.second.end(), part.second.begin());
  }

  /// Makes one read of a scalar whose bytes are all read.
  void merge_bytes()
  {
    std::map<keyt, std::pair<unsigned, expr2tc>> scalars;
    for (const auto &[key, expr] : reads)
    {
      if (!is_byte_extract2t(expr))
        continue;
      keyt scalar = key;
      scalar.second.pop_back();
      auto &[count, source] = scalars[scalar];
      ++count;
      source = to_byte_extract2t(expr).source_value;
    }
    for (const auto &[key, scalar] : scalars)
      if (scalar.first == scalar_bytes(scalar.second->type))
        reads.emplace(key, scalar.second);
  }

  std::optional<uint64_t> model_position(const expr2tc &index)
  {
    if (quantified)
      return std::nullopt;
    const expr2tc value = smt_conv.get(index);
    if (!value || !is_constant_int2t(value))
      return std::nullopt;
    // -1 and SIZE_MAX select the same element.
    BigInt i = to_constant_int2t(value).value;
    if (i.is_negative())
      i += BigInt::power2(64);
    if (!i.is_uint64())
      return std::nullopt;
    return i.to_uint64();
  }

  void visit_symbol(const expr2tc &expr, const patht &path)
  {
    const auto [it, is_new] = symbols.try_emplace(expr);
    if (is_new)
    {
      const std::string name = to_symbol2t(expr).get_symbol_name();
      const auto definition = definitions.find(name);
      it->second = {
        name, definition == definitions.end() ? nullptr : definition->second};
    }
    const auto &[name, definition] = it->second;
    if (!seen.emplace(name, path).second)
      return;
    if (definition)
      pending.emplace_back(definition, path);
    else if (has_prefix(name.as_string(), "symex_dynamic::"))
    {
      const patht outwards(path.rbegin(), path.rend());
      expr2tc part = expr;
      for (const selectort &selector : outwards)
        part = select(part, selector);
      reads.emplace(keyt(name.as_string(), outwards), part);
    }
  }

  void visit_operands(const expr2tc &expr)
  {
    const bool outer = quantified;
    quantified |= is_forall2t(expr) || is_exists2t(expr);
    expr->foreach_operand([&](const expr2tc &e) { visit(e, {}); });
    quantified = outer;
  }

  /// An address depends on the indices in it, not on what the object holds.
  void visit_address(expr2tc object)
  {
    for (;;)
    {
      if (is_index2t(object))
      {
        visit(to_index2t(object).index, {});
        object = to_index2t(object).source_value;
      }
      else if (is_member2t(object))
        object = to_member2t(object).source_value;
      else if (is_symbol2t(object))
        return;
      else
      {
        visit(object, {});
        return;
      }
    }
  }

  void visit_index(const index2t &expr, patht path)
  {
    visit(expr.index, {});
    const std::optional<uint64_t> index = model_position(expr.index);
    if (!index || !is_array_type(expr.source_value))
    {
      visit(expr.source_value, {});
      return;
    }
    path.push_back({selectort::element, *index});
    visit(expr.source_value, std::move(path));
  }

  void visit_member(const member2t &expr, patht path)
  {
    // The members of a union share their bytes.
    if (!is_struct_type(expr.source_value))
    {
      visit(expr.source_value, {});
      return;
    }
    path.push_back(member_selector(expr.source_value->type, expr.member));
    visit(expr.source_value, std::move(path));
  }

  /// Visits what `path` selects of `source` with `updated` replaced by
  /// `value`; a nullopt can be any part.
  void visit_update(
    const expr2tc &source,
    const std::optional<selectort> &updated,
    const expr2tc &value,
    patht path)
  {
    if (!updated || path.empty())
    {
      visit(source, {});
      visit(value, {});
      return;
    }
    if (!(path.back() == *updated))
    {
      visit(source, std::move(path));
      return;
    }
    path.pop_back();
    visit(value, std::move(path));
  }

  void visit_with(const with2t &expr, patht path)
  {
    std::optional<selectort> updated;
    if (is_struct_type(expr.type))
      updated = member_selector(
        expr.type, to_constant_string2t(expr.update_field).value);
    else if (is_array_type(expr.type))
    {
      visit(expr.update_field, {});
      if (const auto index = model_position(expr.update_field))
        updated = {selectort::element, *index};
    }
    if (!path.empty() || !is_struct_type(expr.type))
    {
      visit_update(
        expr.source_value, updated, expr.update_value, std::move(path));
      return;
    }
    // Member by member, so that an overwritten one is not read.
    for (size_t i = 0; i < to_struct_type(expr.type).members.size(); ++i)
      visit_update(
        expr.source_value,
        updated,
        expr.update_value,
        {{selectort::member, i}});
  }

  /// The byte of the scalar `source` at `offset`; nullopt if not known.
  std::optional<selectort>
  model_byte(const expr2tc &source, const expr2tc &offset, bool big_endian)
  {
    const std::optional<uint64_t> position = model_position(offset);
    if (big_endian || !position || *position >= scalar_bytes(source->type))
      return std::nullopt;
    return selectort{selectort::byte, *position};
  }

  void visit_byte_extract(const byte_extract2t &expr)
  {
    visit(expr.source_offset, {});
    const std::optional<selectort> byte =
      model_byte(expr.source_value, expr.source_offset, expr.big_endian);
    const bool single = byte && scalar_bytes(expr.type) == 1;
    visit(expr.source_value, single ? patht{*byte} : patht{});
  }

  void visit_byte_update(const byte_update2t &expr, const patht &path)
  {
    visit(expr.source_offset, {});
    std::optional<selectort> updated;
    if (scalar_bytes(expr.update_value->type) == 1)
      updated =
        model_byte(expr.source_value, expr.source_offset, expr.big_endian);
    if (!updated || !path.empty())
    {
      visit_update(expr.source_value, updated, expr.update_value, path);
      return;
    }
    // Byte by byte, so that an overwritten one is not read.
    for (unsigned i = 0; i < scalar_bytes(expr.type); ++i)
      visit_update(
        expr.source_value, updated, expr.update_value, {{selectort::byte, i}});
  }

  void visit_if(const if2t &expr, const patht &path)
  {
    visit(expr.cond, {});
    const tvt taken =
      quantified ? tvt(tvt::TV_UNKNOWN) : smt_conv.l_get(expr.cond);
    if (!taken.is_false())
      visit(expr.true_value, path);
    if (!taken.is_true())
      visit(expr.false_value, path);
  }

  /// The operand of an aggregate literal that `path` selects; nil if none.
  static expr2tc selected_operand(const expr2tc &expr, const patht &path)
  {
    if (path.empty())
      return expr2tc();
    const uint64_t position = path.back().position;
    if (is_constant_array_of2t(expr))
      return to_constant_array_of2t(expr).initializer;
    if (is_constant_struct2t(expr))
      return to_constant_struct2t(expr).datatype_members[position];
    if (
      is_constant_array2t(expr) &&
      position < to_constant_array2t(expr).datatype_members.size())
      return to_constant_array2t(expr).datatype_members[position];
    return expr2tc();
  }

  void visit(const expr2tc &expr, patht path)
  {
    if (!expr)
      return;
    // Only a scalar is read by the byte.
    if (
      !path.empty() && path.back().kind == selectort::byte &&
      !scalar_bytes(expr->type))
      path.clear();
    // Conditions share subterms, so a walk without this can be exponential.
    if (path.empty() && !quantified && !read_whole.insert(expr).second)
      return;
    switch (expr->expr_id)
    {
    case expr2t::symbol_id:
    {
      visit_symbol(expr, path);
      return;
    }
    case expr2t::address_of_id:
    {
      visit_address(to_address_of2t(expr).ptr_obj);
      return;
    }
    case expr2t::index_id:
    {
      visit_index(to_index2t(expr), std::move(path));
      return;
    }
    case expr2t::member_id:
    {
      visit_member(to_member2t(expr), std::move(path));
      return;
    }
    case expr2t::with_id:
    {
      visit_with(to_with2t(expr), std::move(path));
      return;
    }
    case expr2t::if_id:
    {
      visit_if(to_if2t(expr), path);
      return;
    }
    case expr2t::byte_extract_id:
    {
      visit_byte_extract(to_byte_extract2t(expr));
      return;
    }
    case expr2t::byte_update_id:
    {
      visit_byte_update(to_byte_update2t(expr), path);
      return;
    }
    default:
      break;
    }
    const expr2tc operand = selected_operand(expr, path);
    if (!operand)
    {
      visit_operands(expr);
      return;
    }
    path.pop_back();
    visit(operand, std::move(path));
  }
};
} // namespace

std::vector<expr2tc> uninitialised_heap_reads(
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  return heap_readst(target, smt_conv).collect();
}
