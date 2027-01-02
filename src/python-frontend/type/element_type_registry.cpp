#include <python-frontend/type/element_type_registry.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python_expr_builder.h>
#include <irep2/irep2_utils.h>

#include <util/lang/c_types.h>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <utility>

namespace
{
bool is_string_type(const typet &t)
{
  return (t.is_array() && type_utils::is_char_integer(t.subtype())) ||
         (t.is_pointer() && type_utils::is_char_integer(t.subtype()));
}

/// Whether the entry @p e names a type. A str or None, for one, does not.
bool has_known_type(const element_type_registry::entry &e)
{
  return !python_expr::is_void_pointer(e.second);
}

bool is_integer_type(const typet &t)
{
  const type2tc probe = python_expr::scalar_probe_type(t);
  return is_signedbv_type(probe) || is_unsignedbv_type(probe);
}

bool is_float_type(const typet &t)
{
  return is_floatbv_type(python_expr::scalar_probe_type(t));
}

bool is_int_or_float(const typet &t)
{
  return is_integer_type(t) || is_float_type(t);
}

// The type python_list::get_list_element_info stores an element as, so the type
// it is read back as: a char from indexing a str becomes a one-character str,
// and an int takes its storage type.
typet stored_element_type(const typet &t)
{
  if (type_utils::is_char_integer(t))
    return array_typet(char_type(), from_integer(2, size_type()));
  return type_handler::int_storage_type(t);
}
} // namespace

void element_type_registry::record(
  const std::string &id,
  const std::string &elem_id,
  const typet &elem_type,
  type_slot slot)
{
  if (settle_placeholder(id, slot))
    map_for(slot).erase(id);
  const entry added(elem_id, stored_element_type(elem_type));
  note_mix(id, added, slot);
  map_for(slot)[id].push_back(added);
}

void element_type_registry::insert(
  const std::string &id,
  size_t position,
  const std::string &elem_id,
  const typet &elem_type)
{
  record(id, elem_id, elem_type);
  entries &held = map_for(type_slot::elements)[id];
  std::rotate(
    held.begin() + std::min(position, held.size() - 1),
    held.end() - 1,
    held.end());
}

bool element_type_registry::is_mixed(const std::string &id) const
{
  return mixed_.contains(id);
}

void element_type_registry::mark_mixed(const std::string &id)
{
  mixed_.insert(id);
}

bool element_type_registry::read_alike(const entry &l, const entry &r) const
{
  if (!has_known_type(l) || !has_known_type(r))
    return true;
  if (is_string_type(l.second) && is_string_type(r.second))
    return true;
  if (l.second != r.second)
    return false;
  const bool l_rec = !l.first.empty() && find(l.first);
  const bool r_rec = !r.first.empty() && find(r.first);
  if (!l_rec || !r_rec)
    return l_rec == r_rec;
  // Lists of different lengths read alike when all they hold is one number
  // type.
  const typet type = uniform_element_type(l.first);
  return is_int_or_float(type) ? type == uniform_element_type(r.first)
                               : same_element_types(l.first, r.first);
}

void element_type_registry::note_mix(
  const std::string &id,
  const entry &added,
  type_slot slot)
{
  if (slot != type_slot::elements)
    return;
  const entries *held = find(id);
  if (!held)
    return;
  const auto known = std::find_if(held->begin(), held->end(), has_known_type);
  if (known != held->end() && !read_alike(*known, added))
    mixed_.insert(id);
}

void element_type_registry::assign_on_one_path(
  const std::string &from,
  const std::string &to)
{
  if (const entries *held = find(from))
    note_mix(to, entry(held->front()), type_slot::elements);
  if (!is_mixed(to))
  {
    assign_from(from, to);
    return;
  }
  const entries *before = find(to);
  const entries other = before ? *before : entries();
  assign_from(from, to);
  mark_mixed(to);
  // Only the other path has elements past the end of @p from.
  entries &joined = map_for(type_slot::elements)[to];
  if (joined.size() < other.size())
    joined.insert(joined.end(), other.begin() + joined.size(), other.end());
}

void element_type_registry::assign(
  const std::string &id,
  const typet &elem_type,
  type_slot slot)
{
  if (slot == type_slot::elements)
    placeholders_.erase(id);
  map_for(slot)[id] = {entry(std::string(), elem_type)};
}

const element_type_registry::entry *element_type_registry::common_entry(
  const entry &l,
  const entry &r,
  type_slot slot) const
{
  if (l.second != r.second)
    return nullptr;
  const entries *el = l.first.empty() ? nullptr : find(l.first, slot);
  const entries *er = r.first.empty() ? nullptr : find(r.first, slot);
  if (!el || !er)
    return el == er ? &l : nullptr;
  if (same_element_types(l.first, r.first, slot))
    return &l;
  // Lists of different lengths read alike when all they hold is one scalar
  // type.
  const typet type = uniform_element_type(l.first, slot);
  return is_int_or_float(type) && type == uniform_element_type(r.first, slot)
           ? &l
           : nullptr;
}

bool element_type_registry::assign_join(
  const std::vector<std::string> &from,
  const std::string &to,
  type_slot slot)
{
  entries joined;
  for (const std::string &id : from)
  {
    const entries *held = find(id, slot);
    if (!held)
      return false;
    for (size_t i = 0; i < held->size(); ++i)
    {
      const entry &r = (*held)[i];
      if (i == joined.size())
      {
        joined.push_back(r);
        continue;
      }
      entry &l = joined[i];
      if (const entry *common = common_entry(l, r, slot))
        l = *common;
      else if (is_int_or_float(l.second) && is_int_or_float(r.second))
        l = entry("", double_type());
      else if (is_string_type(l.second) && is_string_type(r.second))
        l = entry("", pointer_typet(char_type()));
      else
        return false;
    }
  }
  if (slot == type_slot::elements)
  {
    placeholders_.erase(to);
    if (std::any_of(from.begin(), from.end(), [&](const std::string &id) {
          return is_mixed(id) || !read_alike(find(id)->front(), joined.front());
        }))
      mixed_.insert(to);
  }
  map_for(slot)[to] = std::move(joined);
  return true;
}

void element_type_registry::assign_placeholder(
  const std::string &id,
  const typet &elem_type)
{
  assign(id, elem_type);
  placeholders_[id] = {elem_type, true};
}

bool element_type_registry::settle_placeholder(
  const std::string &id,
  type_slot slot)
{
  if (slot != type_slot::elements)
    return false;
  auto it = placeholders_.find(id);
  return it != placeholders_.end() && std::exchange(it->second.active, false);
}

void element_type_registry::set_element_type(
  const std::string &id,
  size_t index,
  const typet &elem_type,
  type_slot slot)
{
  settle_placeholder(id, slot);
  auto &entries_list = map_for(slot)[id];
  if (index < entries_list.size())
    entries_list[index].second = elem_type;
  else
  {
    entries_list.resize(index + 1, std::make_pair(std::string(), typet()));
    entries_list[index].second = elem_type;
  }
}

void element_type_registry::assign_from(
  const std::string &from,
  const std::string &to,
  type_slot slot)
{
  assign_from(*this, from, to, slot);
}

void element_type_registry::assign_from(
  const element_type_registry &source,
  const std::string &from,
  const std::string &to,
  type_slot slot)
{
  const entries *found = source.find(from, slot);
  if (!found)
    return;

  // @p from may be @p to; copy first so the assignment does not overwrite the
  // sequence being read.
  entries copied = *found;
  map_for(slot)[to] = std::move(copied);
  if (slot != type_slot::elements || from == to)
    return;
  if (source.is_mixed(from))
    mixed_.insert(to);
  else
    mixed_.erase(to);
  placeholders_.erase(to);
  if (
    auto it = source.placeholders_.find(from); it != source.placeholders_.end())
  {
    const placeholder held = it->second;
    placeholders_[to] = held;
  }
}

void element_type_registry::append_from(
  const std::string &from,
  const std::string &to,
  size_t times,
  type_slot slot)
{
  const entries *source = find(from, slot);
  if (!source || times == 0)
    return;

  // Snapshot @p from: when @p to is @p from, appending would otherwise both
  // invalidate the source iterators and let each repetition read back what the
  // previous one appended, growing the sequence exponentially in @p times.
  const entries copied = *source;
  if (settle_placeholder(to, slot))
    map_for(slot).erase(to);
  note_mix(to, copied.front(), slot);
  if (slot == type_slot::elements && is_mixed(from))
    mixed_.insert(to);
  entries &target = map_for(slot)[to];
  target.reserve(target.size() + (copied.size() * times));
  for (size_t i = 0; i < times; ++i)
    target.insert(target.end(), copied.begin(), copied.end());
}

void element_type_registry::pop_last(const std::string &id, type_slot slot)
{
  if (const size_t n = size(id, slot))
    erase_at(id, n - 1, slot);
}

void element_type_registry::erase_at(
  const std::string &id,
  size_t index,
  type_slot slot)
{
  slot_map &m = map_for(slot);
  auto it = m.find(id);
  if (it == m.end() || index >= it->second.size())
    return;

  it->second.erase(it->second.begin() + index);
  if (!it->second.empty())
    return;
  m.erase(it);
  if (slot != type_slot::elements)
    return;
  if (auto held = placeholders_.find(id); held != placeholders_.end())
    assign_placeholder(id, typet(held->second.type));
}

void element_type_registry::reverse(const std::string &id, type_slot slot)
{
  slot_map &m = map_for(slot);
  auto it = m.find(id);
  if (it == m.end() || it->second.size() <= 1)
    return;
  std::reverse(it->second.begin(), it->second.end());
}

void element_type_registry::replace(
  const std::string &id,
  size_t index,
  const std::string &elem_id,
  const typet &elem_type,
  type_slot slot)
{
  settle_placeholder(id, slot);
  slot_map &m = map_for(slot);
  auto it = m.find(id);
  if (it == m.end())
    return;
  note_mix(id, {elem_id, elem_type}, slot);
  if (index < it->second.size())
    it->second[index] = {elem_id, elem_type};
  else
    m.erase(it);
}

const element_type_registry::entries *
element_type_registry::find(const std::string &id, type_slot slot) const
{
  const slot_map &m = map_for(slot);
  auto it = m.find(id);
  if (it == m.end() || it->second.empty())
    return nullptr;
  return &it->second;
}

size_t element_type_registry::size(const std::string &id, type_slot slot) const
{
  const entries *e = find(id, slot);
  return e ? e->size() : 0;
}

typet element_type_registry::element_type(
  const std::string &id,
  size_t index,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e)
    return typet();

  if (index >= e->size())
    index = 0;

  return (*e)[index].second;
}

typet element_type_registry::last_element_type(
  const std::string &id,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  return e ? e->back().second : typet();
}

std::string element_type_registry::element_id(
  const std::string &id,
  size_t index,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e || index >= e->size())
    return {};
  return (*e)[index].first;
}

bool element_type_registry::has_mixed_numeric(
  const std::string &id,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e)
    return false;

  bool has_int = false;
  bool has_float = false;
  for (const entry &elem : *e)
  {
    if (is_float_type(elem.second))
      has_float = true;
    else if (is_integer_type(elem.second))
      has_int = true;
  }
  return has_int && has_float;
}

bool element_type_registry::mixes_str_and_number(
  const std::string &id,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e)
    return false;
  std::vector<typet> types;
  for (const entry &elem : *e)
    types.push_back(elem.second);
  return mixes_str_and_number(types);
}

bool element_type_registry::mixes_str_and_number(
  const std::vector<typet> &types)
{
  auto is_str = [](const typet &t) {
    return (t.is_array() || t.is_pointer()) &&
           type_utils::is_char_integer(t.subtype());
  };
  auto is_number = [](const typet &t) {
    const type2tc probe = python_expr::scalar_probe_type(t);
    return is_signedbv_type(probe) || is_unsignedbv_type(probe) ||
           is_floatbv_type(probe) || is_bool_type(probe);
  };
  return std::any_of(types.begin(), types.end(), is_str) &&
         std::any_of(types.begin(), types.end(), is_number);
}

bool element_type_registry::same_element_types(
  const std::string &a,
  const std::string &b,
  type_slot slot) const
{
  // Bounds the walk when a list records itself as an element (l.append(l)).
  constexpr size_t max_depth = 8;
  std::vector<std::pair<std::string, std::string>> pending{{a, b}};
  for (size_t depth = 0; !pending.empty(); ++depth)
  {
    if (depth == max_depth)
      return false;
    std::vector<std::pair<std::string, std::string>> next;
    for (const auto &[x, y] : pending)
    {
      if (x == y)
        continue;
      const entries *ex = find(x, slot);
      const entries *ey = find(y, slot);
      if (!ex || !ey || ex->size() != ey->size())
        return false;
      for (size_t i = 0; i < ex->size(); ++i)
      {
        const entry &l = (*ex)[i];
        const entry &r = (*ey)[i];
        if (l.second != r.second)
          return false;
        const bool l_rec = !l.first.empty() && find(l.first, slot);
        const bool r_rec = !r.first.empty() && find(r.first, slot);
        if (l_rec != r_rec)
          return false;
        if (l_rec)
          next.emplace_back(l.first, r.first);
      }
    }
    pending = std::move(next);
  }
  return true;
}

typet element_type_registry::uniform_element_type(
  const std::string &id,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e)
    return typet();

  const typet &first = e->front().second;
  const bool uniform =
    std::all_of(e->begin(), e->end(), [&first](const entry &elem) {
      return elem.second == first;
    });
  return uniform ? first : typet();
}

typet element_type_registry::numeric_element_type(
  const std::string &id,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e)
    return typet();

  bool has_float = false;
  for (const entry &elem : *e)
  {
    if (is_float_type(elem.second))
      has_float = true;
    else if (!is_integer_type(elem.second))
      return typet(); // non-numeric element: not a numeric list
  }

  // int/float mix (or all-float): Python promotes to float, read as double.
  if (has_float)
    return double_type();

  // All integers: require one shared integer type for a sound single-type read.
  return uniform_element_type(id, slot);
}

typet element_type_registry::homogeneous_element_type(
  const std::string &id,
  const std::string &func_name,
  type_slot slot) const
{
  const entries *e = find(id, slot);
  if (!e)
    return typet();

  const typet elem_type = e->front().second;

  bool has_int = is_integer_type(elem_type);
  bool has_float = is_float_type(elem_type);

  for (size_t i = 1; i < e->size(); i++)
  {
    const typet &current_elem_type = (*e)[i].second;

    // All char arrays and char pointers are compatible string types.
    if (is_string_type(elem_type) && is_string_type(current_elem_type))
      continue;

    if (is_float_type(current_elem_type))
      has_float = true;
    else if (is_integer_type(current_elem_type))
      has_int = true;

    // Only int<->float mixing is allowed (Python promotes int to float).
    // Any other mismatch — including different-width or signed/unsigned
    // integers — is an error.
    const bool int_float_mix =
      (is_float_type(elem_type) && is_integer_type(current_elem_type)) ||
      (is_integer_type(elem_type) && is_float_type(current_elem_type));
    if (elem_type != current_elem_type && !int_float_mix)
    {
      throw std::runtime_error(
        "Type mismatch in " + func_name +
        "() call: list contains mixed types. "
        "ESBMC currently requires all elements to have the same type for " +
        func_name + "().");
    }
  }

  // Mixed int and float: Python promotes int to float for comparisons
  if (has_int && has_float)
    return double_type();

  return elem_type;
}

element_type_registry::entry
element_type_registry::memoized_pop(const std::string &site) const
{
  auto it = pop_memo_.find(site);
  return it != pop_memo_.end() ? it->second : entry();
}

void element_type_registry::memoize_pop(
  const std::string &site,
  const entry &popped)
{
  pop_memo_[site] = popped;
}

// The type_flag and float_type_id of the elements of every list in @p lists;
// a null entry, a list with nothing recorded, adds none.
static void flags_of(
  const std::vector<const element_type_registry::entries *> &lists,
  const type_handler &th,
  int &type_flag,
  size_t &float_type_id)
{
  type_flag = 0;
  float_type_id = 0;

  bool has_float = false;
  bool has_int = false;
  bool is_string = false;

  for (const element_type_registry::entries *e : lists)
    for (size_t k = 0; e && k < e->size(); ++k)
    {
      const typet &elem_type = (*e)[k].second;
      if (is_float_type(elem_type))
      {
        if (!has_float)
        {
          float_type_id =
            std::hash<std::string>{}(th.type_to_string(elem_type));
          has_float = true;
        }
      }
      else if (is_string_type(elem_type))
        is_string = true;
      else
        has_int = true;
    }

  if (is_string)
    type_flag = 2;
  else if (has_float && has_int)
    type_flag = 3;
  else if (has_float)
    type_flag = 1;
  else
    type_flag = 0;
}

void element_type_registry::type_flags(
  const std::string &id,
  const type_handler &th,
  int &type_flag,
  size_t &float_type_id,
  type_slot slot) const
{
  flags_of({find(id, slot)}, th, type_flag, float_type_id);
}

bool element_type_registry::nested_type_flags(
  const std::string &id,
  const type_handler &th,
  int &type_flag,
  size_t &float_type_id) const
{
  const entries *e = find(id);
  if (!e)
    return false;
  std::vector<const entries *> inner;
  for (const entry &elem : *e)
  {
    if (elem.first.empty() || !type_handler::is_list_type(elem.second))
      return false;
    inner.push_back(find(elem.first));
  }
  flags_of(inner, th, type_flag, float_type_id);
  return true;
}
