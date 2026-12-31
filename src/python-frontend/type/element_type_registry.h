#pragma once

#include <util/irep/type.h>

#include <array>
#include <cassert>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

class type_handler;

/// Selects which per-instance element-type sequence a registry query addresses.
///
/// Each slot is a separate namespace: a lookup in one slot can never observe
/// entries recorded in another. The dict slots rely on that isolation — see
/// python_dict_handler for why recording value types where the values-list's
/// own element types live would misread dict storage (github_3719_4).
enum class type_slot
{
  /// The container's own elements: lists, sets, tuples, and a dict's internal
  /// keys/values lists.
  elements,
  /// A literal dict's per-value types, keyed by its values-list symbol id.
  /// Lets a subscript read detect a heterogeneous int/float dict.
  dict_value_types,
  /// The uniform element type of a literal dict's list-typed values, keyed by
  /// its values-list symbol id, so a d[k] list read can type inner elements.
  dict_value_list_elems,
  /// Number of slots. Not a slot itself.
  slot_count,
};

/// The single owner of per-instance element-type tracking for the Python
/// frontend: "which types does this container instance hold?".
///
/// One instance lives on python_converter, so the tracked state has the
/// lifetime of a conversion rather than of the process. Every container
/// operation that must forward element types through it — a slice, a sort, a
/// pop, a dict subscript — consults this registry instead of reaching into a
/// shared map, so a new operation has one place to preserve type information.
///
/// Invariant: an instance is either absent or has at least one recorded entry.
/// Only record()/assign()/assign_from()/append_from() create entries and each
/// adds at least one, so queries never observe a present-but-empty instance.
/// find() therefore answers both "is anything recorded?" and "is this known?".
class element_type_registry
{
public:
  /// A recorded element: its symbol id, empty when the type came from an
  /// annotation rather than a concrete element expression, and its type.
  using entry = std::pair<std::string, typet>;
  using entries = std::vector<entry>;

  void record(
    const std::string &id,
    const std::string &elem_id,
    const typet &elem_type,
    type_slot slot = type_slot::elements);

  /// Records an element that `insert(position, x)` places at @p position, or
  /// at the end when @p position is past it.
  void insert(
    const std::string &id,
    size_t position,
    const std::string &elem_id,
    const typet &elem_type);

  /// Updates the type of the element at @p index.
  void set_element_type(
    const std::string &id,
    size_t index,
    const typet &elem_type,
    type_slot slot = type_slot::elements);

  /// Replaces @p id's entries with one entry of @p elem_type, which index
  /// lookups past it reuse as the type of every element.
  void assign(
    const std::string &id,
    const typet &elem_type,
    type_slot slot = type_slot::elements);

  /// Gives an empty instance one entry of @p elem_type that stands in for
  /// elements nothing records, such as those a callee appends. The first
  /// recorded element replaces it, and it returns when the last one goes.
  void assign_placeholder(const std::string &id, const typet &elem_type);

  /// Replaces @p to's entries with @p from's, leaving @p to untouched when
  /// @p from has nothing recorded. @p from is read in @p source, if given.
  void assign_from(
    const element_type_registry &source,
    const std::string &from,
    const std::string &to,
    type_slot slot = type_slot::elements);
  void assign_from(
    const std::string &from,
    const std::string &to,
    type_slot slot = type_slot::elements);

  /// Appends @p from's entries onto @p to's, @p times over. @p from is read
  /// once, so `to == from` (a `l = l * n` repetition) repeats the original
  /// sequence rather than compounding what earlier repetitions appended.
  void append_from(
    const std::string &from,
    const std::string &to,
    size_t times = 1,
    type_slot slot = type_slot::elements);

  /// Removes the most recently recorded entry, mirroring a pop from the end.
  /// Erases the instance when its last entry goes, preserving the invariant.
  void pop_last(const std::string &id, type_slot slot = type_slot::elements);

  /// Removes the entry at @p index, mirroring pop(index); a no-op when it is
  /// out of bounds. Erases the instance when its last entry goes.
  void erase_at(
    const std::string &id,
    size_t index,
    type_slot slot = type_slot::elements);

  /// Mirrors an in-place reversal so later index-based lookups stay correct.
  /// A no-op for an unknown or single-element instance.
  void reverse(const std::string &id, type_slot slot = type_slot::elements);

  /// Mirrors a store of @p elem_id, of type @p elem_type, into element
  /// @p index. An index outside the recorded entries (e.g. one not known
  /// statically) erases the instance, since no single entry can be updated.
  void replace(
    const std::string &id,
    size_t index,
    const std::string &elem_id,
    const typet &elem_type,
    type_slot slot = type_slot::elements);

  size_t
  size(const std::string &id, type_slot slot = type_slot::elements) const;

  /// Whether @p id has held elements that do not read alike, such as an int
  /// and a list. A change that the conversion cannot follow (a pop on one path,
  /// in a loop or in a callee) may have moved them, so its entries are a guess
  /// that a read has to check.
  bool is_mixed(const std::string &id) const;
  void mark_mixed(const std::string &id);

  /// assign_from() for a rebinding of @p to that not every path runs.
  void assign_on_one_path(const std::string &from, const std::string &to);

  /// The recorded entries, or nullptr when nothing is recorded.
  const entries *
  find(const std::string &id, type_slot slot = type_slot::elements) const;

  /// The type at @p index, falling back to the first element's type when
  /// @p index is out of bounds. Nil when nothing is recorded.
  typet element_type(
    const std::string &id,
    size_t index = 0,
    type_slot slot = type_slot::elements) const;

  /// The last recorded element's type; nil when nothing is recorded.
  typet last_element_type(
    const std::string &id,
    type_slot slot = type_slot::elements) const;

  /// The symbol id at @p index; empty when out of bounds or unrecorded.
  /// Unlike element_type(), an out-of-bounds index does not fall back.
  std::string element_id(
    const std::string &id,
    size_t index,
    type_slot slot = type_slot::elements) const;

  /// True when both integer and floating-point elements are recorded.
  bool has_mixed_numeric(
    const std::string &id,
    type_slot slot = type_slot::elements) const;

  /// True when both a string and a number (int, float or bool) are recorded:
  /// no single static type reads every element.
  bool mixes_str_and_number(
    const std::string &id,
    type_slot slot = type_slot::elements) const;
  static bool mixes_str_and_number(const std::vector<typet> &types);

  /// Records for @p to, index by index, a type that reads the element any of
  /// @p from holds there: their shared type, double_type() for an int and a
  /// float (a float read dispatches on the stored type_id), char * for two str
  /// of different lengths, or the one entry when only one has that index.
  /// Records nothing, and returns false, when one of them records nothing or
  /// two entries have no common read type, such as nested lists of an int and
  /// of a str.
  bool assign_join(
    const std::vector<std::string> &from,
    const std::string &to,
    type_slot slot = type_slot::elements);
  /// True when @p a and @p b are both recorded with the same element types, and
  /// every recorded element of one pairs with an equally recorded element of
  /// the other, so a read through either types alike.
  bool same_element_types(
    const std::string &a,
    const std::string &b,
    type_slot slot = type_slot::elements) const;

  /// The shared type of every recorded element, or nil when nothing is
  /// recorded or the elements disagree.
  typet uniform_element_type(
    const std::string &id,
    type_slot slot = type_slot::elements) const;

  /// Non-throwing element type of an all-numeric instance: double_type() when
  /// int and float mix (Python promotes int to float), the single shared
  /// integer type when every element shares it, otherwise nil — including for
  /// any non-numeric element or integers of differing widths.
  typet numeric_element_type(
    const std::string &id,
    type_slot slot = type_slot::elements) const;

  /// The common element type for an operation requiring one, promoting an
  /// int/float mix to double_type() as Python does. Nil when nothing is
  /// recorded.
  /// @throws std::runtime_error when the elements mix incompatibly, naming
  ///         @p func_name.
  typet homogeneous_element_type(
    const std::string &id,
    const std::string &func_name,
    type_slot slot = type_slot::elements) const;

  /// The element type already answered for one syntactic pop() site, or nil
  /// when that site has not been answered yet. The assignment path converts
  /// its RHS more than once, and a pop consumes a recorded entry, so the
  /// second conversion must replay the first answer rather than consume
  /// another entry (#4780).
  typet memoized_pop_type(const std::string &site) const;

  void memoize_pop_type(const std::string &site, const typet &elem_type);

  /// Computes the type_flag and float_type_id encoding shared with
  /// __ESBMC_list_sort and __ESBMC_list_lt:
  ///   0 = all-integer, 1 = all-float, 2 = string, 3 = mixed int+float.
  /// Inspects one instance only; a caller comparing two operands (e.g. an int
  /// list against a float list) must merge both flags itself.
  void type_flags(
    const std::string &id,
    const type_handler &th,
    int &type_flag,
    size_t &float_type_id,
    type_slot slot = type_slot::elements) const;

  /// type_flags merged over the inner lists, when every element of @p id is
  /// a recorded list; false otherwise.
  bool nested_type_flags(
    const std::string &id,
    const type_handler &th,
    int &type_flag,
    size_t &float_type_id) const;

private:
  using slot_map = std::unordered_map<std::string, entries>;

  slot_map &map_for(type_slot slot)
  {
    assert(slot < type_slot::slot_count);
    return maps_[static_cast<size_t>(slot)];
  }

  const slot_map &map_for(type_slot slot) const
  {
    assert(slot < type_slot::slot_count);
    return maps_[static_cast<size_t>(slot)];
  }

  std::array<slot_map, static_cast<size_t>(type_slot::slot_count)> maps_;

  struct placeholder
  {
    typet type;
    /// Whether the instance's only entry is the placeholder.
    bool active;
  };

  /// Whether an element of either entry can be read as the other's type.
  bool read_alike(const entry &l, const entry &r) const;

  /// Marks @p id as mixed when @p added and its first entry do not read alike.
  void note_mix(const std::string &id, const entry &added, type_slot slot);

  /// The one of @p l and @p r that types a read of either, or nullptr.
  const entry *
  common_entry(const entry &l, const entry &r, type_slot slot) const;

  /// Makes @p id's entries real; returns whether they were its placeholder.
  bool settle_placeholder(const std::string &id, type_slot slot);

  /// The `elements` instances given a placeholder.
  std::unordered_map<std::string, placeholder> placeholders_;

  /// The `elements` instances of is_mixed().
  std::unordered_set<std::string> mixed_;

  /// Keyed by "<list id>:<line>:<column>" — one syntactic pop() site.
  std::unordered_map<std::string, typet> pop_memo_;
};
