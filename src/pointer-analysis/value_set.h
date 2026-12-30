#ifndef CPROVER_POINTER_ANALYSIS_VALUE_SET_H
#define CPROVER_POINTER_ANALYSIS_VALUE_SET_H

#include <tuple>
#include <map>
#include <exception>
#include <pointer-analysis/value_sets.h>
#include <optional>
#include <set>
#include <irep2/irep2.h>
#include <util/arith/mp_arith.h>
#include <util/symtab/namespace.h>
#include <util/base/numbering.h>
#include <util/expr/type_byte_size.h>
#include <util/persistent_map.h>
#include <unordered_set>

/** Code for tracking "value sets" across assignments in ESBMC.
 *
 *  The values in a value set are /references/ to /objects/, and additional data
 *  about the reference itself. You can consider any level 1 renamed variable
 *  to be such an object; and a set of them can identify the set of things that
 *  a pointer points at.
 *
 *  The way ESBMC uses this is by keeping a mapping of (l1) pointer variables,
 *  and the set of data objects that they can point at. This mapping is then
 *  updated during the execution of the program, during which the assignments
 *  made are interpreted by the code in value_sett: pointer variable assignments
 *  are detected, their right hand sides interpreted to determine what objects
 *  may be referred to, and the mapping updated to show that the left hand side
 *  variable may point at those objects. Phi nodes are handled by merging the
 *  mappings of each pointer variable.
 *
 *  As well as keeping track of pointer variables and the set of things they can
 *  point at during symbolic execution, a static analysis also uses value_sett
 *  to track pointer variable assignments. This is on an even more abstract
 *  level, to compute a points-to analysis of all the code under test.
 *  That is, the outcome is a set of what all (l0) variables /might/ point at,
 *  This is done using exactly the same mapping/interpretation code, as well
 *  as logic (elsewhere) for computing a fixedpoint, and some black magic that
 *  attempts to statically track dynamically allocated memory.
 *
 *  The only data element stored is a map from l1 variable names (as strings)
 *  to a record of what objects are stored. Data objects are numbered, with the
 *  mapping for that stored in the thread-local static
 *  value_sett::object_numbering. The
 *  primary interfaces to the value_sett object itself are the 'assign' method
 *  (for interpreting a variable assignment) and the get_value_set method, that
 *  takes a variable and returns the set of things it might point at.
 */

/* Index of, and bytes spanned by, the leading component of a value-set suffix
 * `rest` (with its '.' already dropped) among the member @p names. Member
 * names are not identifiers -- clang spells an anonymous member
 * "S::(anonymous at f.c:4:9)", which contains '.' -- so the component is the
 * longest declared name `rest` continues on a component boundary, never
 * whatever precedes the next '.' or '['. */
std::optional<std::pair<size_t, size_t>> match_leading_component(
  const std::vector<irep_idt> &names,
  const std::string &rest);

typedef hash_numbering<expr2tc, irep2_hash> object_numberingt;
typedef hash_numbering<unsigned, std::hash<unsigned>> object_number_numberingt;

class value_sett
{
public:
  /** Primary constructor. Does approximately nothing non-standard. */
  explicit value_sett(const namespacet &_ns)
    : location_number(0),
      ns(_ns),
      xchg_name("value_sett::__ESBMC_xchg_ptr"),
      xchg_num(0)
  {
  }

  /* rec_cache is deliberately not copied: it points into the stack frame of an
   * in-progress query, and a copy can only be taken between queries. */
  value_sett(const value_sett &ref)
    : location_number(ref.location_number),
      values(ref.values),
      ns(ref.ns),
      xchg_name("value_sett::__ESBMC_xchg_ptr"),
      xchg_num(0)
  {
  }

  value_sett &operator=(const value_sett &ref)
  {
    location_number = ref.location_number;
    values = ref.values;
    xchg_name = ref.xchg_name;
    xchg_num = ref.xchg_num;
    // No need to copy ns, it should be the same in all contexts.
    return *this;
  }

  //*********************************** Types
  //************************************

  /** A type for a set of expressions */
  typedef std::set<expr2tc> expr_sett;

  /** Record for an object reference. Any reference to an object is stored as
   *  an objectt, as a map element in an object_mapt. The actual object that
   *  this refers to is determined by the /key/ of this objectt in the
   *  object_mapt map.
   *
   *  This class itself just stores additional information about that reference:
   *  how far into the object does the pointer reference point, if there's an
   *  offset. Alternately, if the offset is not known, due to nondeterminism or
   *  otherwise, then this records that the offset can't be determined
   *  statically and must be evaluated at solver time. */
  class objectt
  {
  public:
    objectt() : offset(0), offset_is_set(true), offset_alignment(0)
    {
    }

    objectt(bool offset_set, unsigned int operand)
    {
      if (offset_set)
      {
        offset_is_set = true;
        offset = BigInt(operand);
        offset_alignment = 1;
      }
      else
      {
        offset_is_set = false;
        offset_alignment = operand;
        assert(offset_alignment != 0);
      }
    }

    explicit objectt(bool offset_set [[maybe_unused]], const BigInt &_offset)
      : offset(_offset), offset_is_set(true)
    {
      assert(offset_set);
      offset_alignment = 1;
    }

    /** Record of the explicit offset into the object. Only valid when
     *  offset_is_set is true. */
    BigInt offset;
    /** Whether or not the offset field of this objectt is valid; if this is
     *  true, then the reference has a fixed offset into the object, the value
     *  of which is in the offset field. If not, then the offset isn't
     *  statically known, and must be handled at solver time. */
    bool offset_is_set;
    /** Least alignment of the offset. When offset_is_set is false, we state
     *  what we think the alignment of this pointer is. This becomes massively
     *  useful if we point at an array, but can know that the pointer is aligned
     *  to the array element edges.
     *  Units are bytes. Zero means N/A. */
    unsigned int offset_alignment;
    /** The bytes [member_begin, member_end) of the object, an array member
     *  the pointer was formed into by indexing it (#9853); begin == end means
     *  none. Once the offset is unknown, accesses outside it are bounds
     *  violations of it. */
    uint64_t member_begin = 0, member_end = 0;
    bool has_member() const
    {
      return member_begin != member_end;
    }
    bool operator==(const objectt &o) const
    {
      return offset_is_set == o.offset_is_set &&
             offset_alignment == o.offset_alignment &&
             (!offset_is_set || offset == o.offset) &&
             member_begin == o.member_begin && member_end == o.member_end;
    }
    bool operator!=(const objectt &o) const
    {
      return !(*this == o);
    }
  };

  /** Datatype for a value set: stores a mapping between some integers and
   *  additional reference data in an objectt object. The integers are indexes
   *  into value_sett::object_numbering, which identifies the l1 variable
   *  being referred to. */
  typedef std::unordered_map<unsigned, objectt> object_mapt;
  class object_map_dt
  {
    // If you said this class looks pretty map like, it's because it used to be
    // a subclass of std::map, which was far too funky for me, thanks.
  public:
    ~object_map_dt()
    {
      for (auto const &it : themap)
        value_sett::obj_numbering_deref(it.first);
    }

    object_map_dt()
    {
    }

    object_map_dt &operator=(const object_map_dt &other) = default;

    object_map_dt(const object_map_dt &ref)
    {
      *this = ref;
      for (auto const &it : themap)
        value_sett::obj_numbering_ref(it.first);
    }
    typedef object_mapt::const_iterator const_iterator;
    typedef object_mapt::iterator iterator;

    objectt &operator[](unsigned i)
    {
      if (themap.find(i) == themap.end())
        value_sett::obj_numbering_ref(i);
      return themap[i];
    }

    const_iterator find(unsigned i) const
    {
      return themap.find(i);
    }

    iterator find(unsigned i)
    {
      return themap.find(i);
    }

    const_iterator begin() const
    {
      return themap.begin();
    }

    const_iterator end() const
    {
      return themap.end();
    }

    std::size_t size(void) const
    {
      return themap.size();
    }

    object_mapt themap;
  };

  /** Record for a particular value set: stores the identity of the variable
   *  that points at this set of objects, and the objects themselves (with
   *  associated offset data).
   *
   *  The canonical name of this entry, stored in value_set::values, is the
   *  'identifier' field concatonated with the 'suffix' field (see docs for
   *  suffix).
   */
  struct entryt
  {
    /** The map of objects -> their offset data. Any key/value pair in this
     *  map represents a object/offset-data (respectively) that this variable
     *  can point at. */
    object_mapt object_map;
    /** The L1 name of the pointer variable that's doing the pointing. */
    std::string identifier;
    /** Additional suffix data -- an L1 variable might actually contain several
     *  pointers. For example, an array of pointer, or a struct with multiple
     *  pointer members. This suffix uniquely distinguishes which pointer
     *  variable (within the l1 variable) this record is for. As an example,
     *  it might read '.ptr' to identify the ptr field of a struct. It might
     *  also be '[]' if this is the value set of an array of pointers: we don't
     *  track each individual element, only the array of them. */
    std::string suffix;

    entryt() = default;

    entryt(std::string _identifier, const std::string &_suffix)
      : identifier(std::move(_identifier)), suffix(_suffix)
    {
    }

    /* Value equality so the persistent map can be structurally diffed
     * (immer::diff). Only invoked on entries the diff cannot skip by
     * pointer identity, i.e. the divergent leaves. */
    bool operator==(const entryt &e) const
    {
      return identifier == e.identifier && suffix == e.suffix &&
             object_map == e.object_map;
    }
    bool operator!=(const entryt &e) const
    {
      return !(*this == e);
    }
  };

  /** Maps each variable to the entryt holding the set of objects it may
   *  point at. Persistent (structurally shared): symex snapshots the whole
   *  map at every goto for the later merge, so a std::unordered_map would
   *  copy O(N) per branch and make symex quadratic in the tracked-symbol
   *  count on branch-heavy inputs. immer's HAMT makes the snapshot O(1) —
   *  the same pattern level1 renaming and guard_seq use. */
  typedef persistent_map<irep_idt, entryt, irep_id_hash> valuest;

  /** Get the natural alignment unit of a reference to e. I don't know a more
   *  appropriate term, but if we were to have an offset into e, then what is
   *  the greatest alignment guarentee that would make sense? i.e., an offset
   *  of 404 into an array of integers gives an alignment guarentee of 4 bytes,
   *  not 404.
   *
   *  For arrays, this is the element size, or 1 if the elements have no size.
   *  For structs, I imagine it's the machine word size (?). Depends on padding.
   *  For integers / other things, it's the machine / word size (?).
   */
  inline unsigned int get_natural_alignment(const expr2tc &e) const
  {
    const type2tc &t = e->type;

    // Null objects are allowed to have symbol types. What alignment to give?
    // Pick 8 bytes, as that's a) word aligned, b) double/uint64_t aligned.
    if (is_null_object2t(e))
      return 8;

    assert(!is_symbol_type(t));
    if (is_array_type(t))
    {
      const array_type2t &arr = to_array_type(t);
      return std::max<uint64_t>(
        type_byte_size_default(arr.subtype, 8).to_uint64(), 1);
    }

    return 8;
  }

  inline unsigned int offset2align(const expr2tc &e, const BigInt &m) const
  {
    unsigned int nat_align = get_natural_alignment(e);
    if (m == 0)
    {
      return nat_align;
    }
    if ((m % nat_align) == 0)
    {
      return nat_align;
    }

    // What's the least alignment available?
    unsigned int max_align = 8;
    do
    {
      // Repeatedly decrease the word size by powers of two, and test to see
      // whether the offset meets that alignment. This will always succeed
      // and exit the loop when the alignment reaches 1.
      if ((m % max_align) == 0)
        return max_align;
      max_align /= 2;
    } while (true);
  }

  /** Convert an object map element to an expression. Formulates either an
   *  object_descriptor irep, or unknown / invalid expr's as appropriate. */
  expr2tc
  to_expr(object_mapt::const_iterator it, bool name_array_member = false) const;

  /** Insert an object record element into an object map.
   *  @param dest The map to insert this record into.
   *  @param it Iterator of existing object record to insert into dest. */
  void set(object_mapt &dest, object_mapt::const_iterator it) const
  {
    // Fetch/insert iterator
    std::pair<object_mapt::iterator, bool> res =
      dest.insert(object_mapt::value_type(it->first, it->second));

    // An entry already present for this object number is left untouched:
    // the assignment below runs only for freshly inserted elements, where
    // it is a no-op.
    if (res.second)
      res.first->second = it->second;
  }

  bool insert(object_mapt &dest, object_mapt::const_iterator it) const
  {
    return insert(dest, it->first, it->second);
  }

  bool insert(object_mapt &dest, const expr2tc &src, const BigInt &offset) const
  {
    return insert(dest, object_numbering.number(src), objectt(true, offset));
  }

  /** Insert an object record into the given object map. This method has
   *  various overloaded instances, that all descend to this particular method.
   *  The essential elements are a) an object map, b) an l1 data object or
   *  the index number (in value_sett::object_numbering) that identifies
   *  it, and c) the offset data for this record.
   *
   *  Rather than just adding this pointer record to the object map, this
   *  method attempts to merge the data in. That is, if the variable might
   *  already point at the same object, attempt to merge the two offset
   *  records. If that fails, then record the offset as being nondeterministic,
   *  and let the SMT solver work it out.
   *
   *  @param dest The object map to insert this record into.
   *  @param n The identifier for the object being referrred to, as indexed by
   *         the value_set::object_numbering mapping.
   *  @param object The offset data for the pointer record being inserted.
   */
  bool insert(object_mapt &dest, unsigned n, const objectt &object) const
  {
    object_mapt::const_iterator it = dest.find(n);
    if (it == dest.end())
    {
      // new
      dest.insert(object_mapt::value_type(n, object));
      return true;
    }

    object_mapt::iterator it2 = dest.find(n);
    objectt &old = it2->second;
    const expr2tc &expr_obj = object_numbering[n];

    // Only a member both records stay in survives the merge.
    const bool member_lost =
      old.has_member() && (old.member_begin != object.member_begin ||
                           old.member_end != object.member_end);
    if (member_lost)
      old.member_begin = old.member_end = 0;

    if (old.offset_is_set && object.offset_is_set)
    {
      if (old.offset == object.offset)
        return member_lost;

      // Merge the tracking for two offsets; take the minimum alignment
      // guaranteed by them.
      unsigned long old_align = offset2align(expr_obj, old.offset);
      unsigned long new_align = offset2align(expr_obj, object.offset);
      old.offset_is_set = false;
      old.offset_alignment = std::min(old_align, new_align);
      return true;
    }

    if (!old.offset_is_set)
    {
      unsigned int oldalign = old.offset_alignment;
      if (!object.offset_is_set)
      {
        // Both object offsets not set; update alignment to minimum of the two
        old.offset_alignment =
          std::min(old.offset_alignment, object.offset_alignment);
        return member_lost || !(old.offset_alignment == oldalign);
      }

      // Old offset unset; new offset set. Compute the alignment of the
      // new object's offset, and take the minimum of that and the old
      // alignment.
      unsigned int new_alignment = offset2align(expr_obj, object.offset);
      old.offset_alignment = std::min(old.offset_alignment, new_alignment);
      return member_lost || !(old.offset_alignment == oldalign);
    }

    // Old offset alignment is set; new isn't.
    unsigned int old_align = offset2align(expr_obj, old.offset);
    old.offset_alignment = std::min(old_align, object.offset_alignment);
    old.offset_is_set = false;
    return true;
  }

  bool
  insert(object_mapt &dest, const expr2tc &expr, const objectt &object) const
  {
    return insert(dest, object_numbering.number(expr), object);
  }

  /** Remove the given pointer value set from the map.
   *  @param name The name of the variable, including suffix, to erase.
   *  @return True when the erase succeeds, false otherwise. */
  bool erase(const std::string &name)
  {
    return !carried.count(name) && values.erase(name);
  }

  /** Record the current set of @p sym under the SSA name @p generation too,
   *  when it is a pointer-width integer that holds an object's address: a
   *  propagated copy of that generation outlives the set of @p sym (#13398). */
  void record_generation(const expr2tc &sym, const expr2tc &generation);

  /** Whether record_generation() stored a set for @p sym. */
  bool has_generation(const symbol2t &sym) const
  {
    return (sym.rlevel == symbol2t::renaming_level::level2 ||
            sym.rlevel == symbol2t::renaming_level::level2_global) &&
           values.find(sym.get_symbol_name()) != nullptr;
  }

  /** Remove the value sets of an object of @p type named @p id: its own and
   *  those of its members and elements, keyed by @p id plus a `.member` or
   *  `[]` suffix. Linear in the type, where scanning the map for @p id would
   *  be linear in every tracked variable. */
  void erase_object(
    const std::string &id,
    const type2tc &type,
    const std::string &suffix = "");

  /** Record that a propagated value reads the object @p id, of @p type, at a
   *  generation it may outlive. The read resolves against the object's current
   *  entries, so its integer ones keep every target from now on (#13398), as
   *  do the pointers in its arrays (#13564). Other pointers are left out: every
   *  later update of one would become weak. */
  void
  carry(const std::string &id, const type2tc &type, const std::string &suffix);

  /** Get the set of things that an expression might point at. Interprets the
   *  given expression, making note of all the pointer variables used by it,
   *  and create a value set of what this expression points at. For example,
   *  the expression:
   *    (foo + 2)
   *  would return the set of all the things 'foo' points at, with the offset
   *  records updated to reflect the offset added by the expression. (Although
   *  not for records where the offset is nondeterministic.
   *
   *  To be clear: the value set returned reflects the values that the entire
   *  expression may evaluate to. That means if you have
   *    ((nondet_bool()) ? foo : bar)
   *  then you'll get everything both foo and bar point at.
   *
   *  This method also looks up values through dereferences and addresses-of.
   *
   *  @param expr The expression to evaluate and determine the set of values
   *         it points to.
   *  @param dest A list to store pointed-at object expressions into.
   *  */
  void get_value_set(
    const expr2tc &expr,
    value_setst::valuest &dest,
    bool name_array_member = false) const;

  /** Clear all value records from this value set. */
  void clear()
  {
    values.clear();
  }

  /** Add a value set for the given variable name and suffix. No effect if the
   *  given record already exists. */
  void add_var(const std::string &id, const std::string &suffix)
  {
    touch_entry(entryt(id, suffix));
  }

  void add_var(const entryt &e)
  {
    touch_entry(e);
  }

  /** Delete the value set for the given variable name and suffix. */
  void del_var(const std::string &id, const std::string &suffix)
  {
    erase(suffix.empty() ? id : concat_key(id, suffix));
  }

  /** The map key is `identifier + suffix`. The suffix is empty on the
   *  overwhelming majority of calls, so avoid building the
   *  concatenated temporary in that case and key directly off the
   *  identifier. */
  static irep_idt entry_key(const entryt &e)
  {
    if (e.suffix.empty())
      return e.identifier;
    return concat_key(e.identifier, e.suffix);
  }

  /** Ensure a record exists for the given entry, without changing an
   *  existing one. The persistent map's values are immutable, so a mutation
   *  is a read-modify-set via update_object_map(). */
  void touch_entry(const entryt &e)
  {
    irep_idt key = entry_key(e);
    if (values.find(key) == nullptr)
      values.set(key, e);
  }

  /** Overwrite (merge=false) or union-into (merge=true) the object map
   *  recorded for the given entry; a carried one is always merged. Only a
   *  genuine change writes the map, so a no-op update never breaks the
   *  record's structural sharing. */
  bool update_object_map(const entryt &e, const object_mapt &om, bool merge)
  {
    irep_idt key = entry_key(e);
    const entryt *cur = values.find(key);
    if (cur == nullptr)
    {
      entryt fresh(e.identifier, e.suffix);
      fresh.object_map = om;
      values.set(key, std::move(fresh));
      return true;
    }
    // Rebuild the record from its keys only — the old object_map is either
    // superseded (overwrite) or unioned into a fresh copy (merge), so copying
    // it off `cur` would be wasted.
    entryt upd(cur->identifier, cur->suffix);
    if (merge || carried.count(id2string(key)))
    {
      upd.object_map = cur->object_map;
      if (!make_union(upd.object_map, om))
        return false;
    }
    else
    {
      if (cur->object_map == om)
        return false;
      upd.object_map = om;
    }
    values.set(key, std::move(upd));
    return true;
  }

  /** Compose the `identifier + suffix` map key into a single pre-sized
   *  buffer, avoiding the temporary that `id2string(id) + suffix` allocates
   *  for the (less common) array/struct-member pointer case. */
  static std::string
  concat_key(const std::string &id, const std::string &suffix)
  {
    std::string key;
    key.reserve(id.size() + suffix.size());
    key = id;
    key += suffix;
    return key;
  }

  /** Add a value set for each variable in the given list. */
  void add_vars(const std::list<entryt> &vars)
  {
    for (const auto &var : vars)
      add_var(var);
  }

  /** Dump the value set's textual representation to the given iostream.
   *  @param out Output stream to write the textual representation too. */
  void output(std::ostream &out) const;

  /** Write a textual representation of the value set to stderr. */
  void dump() const;

  /** Join the two given object maps. Takes all the pointer records from src
   *  and stores them into the dest object map.
   *  @param dest Destination object map to join records into.
   *  @param src Object map to merge into dest.
   *  @return True when dest has been modified. */
  bool make_union(object_mapt &dest, const object_mapt &src) const;

  /** Given another value set tracking object's storage, read all value set
   *  records out and merge them into this object's.
   *  @param new_values Stored set of value sets to merge into this object.
   *  @param keepnew If true, add new pointer records in new_values into this
   *         object's tracking map; if not, discard them.
   *  @return True if a modification occurs. */
  bool make_union(const valuest &new_values, bool keepnew = false);

  bool make_union(const value_sett &new_values, bool keepnew = false)
  {
    return make_union(new_values.values, keepnew);
  }

  /** When using value_sett for static analysis, takes a code statement and
   *  sends any assignments contained within to the assign method.
   *  @param code The statement to interpret. */
  void apply_code(const expr2tc &code);

  /** Interpret an assignment, and update value sets to reflect it.
   *  @param lhs Assignment target expression.
   *  @param rhs Assignment expression, to be interpreted, and its pointer
   *             records assigned to lhs.
   *  @param add_to_sets If true, merge the pointer set from rhs into the
   *         pointer set for lhs. Otherwise, overwrite it. Used for the static
   *         analysis. */
  void assign(const expr2tc &lhs, const expr2tc &rhs, bool add_to_sets = false);
  /** Whether assign() leaves every value set unchanged for a target of this
   *  type, whatever the rhs: a pointer-free struct or union, or an array of
   *  them. A caller can then skip preparing the rhs. */
  static bool ignores_assignment_to(const type2tc &lhs_type);
  /** assign()'s struct/union arm, split out to keep assign() one dispatch. */
  void assign_struct_union(
    const expr2tc &lhs,
    const expr2tc &rhs,
    const type2tc &lhs_type,
    bool add_to_sets);

  /** Interpret a function call during static analysis. Looks up the given
   *  function, and simulates the assignment of all the arguments to the
   *  argument variables in the target function (for pointer tracking).
   *  @param function Symbol of the function to bind arguments into.
   *  @param arguments Vector of argument expressions, will have their pointer
   *         tracking values merged into the corresponding argument variables
   *         in the target function. */
  void do_function_call(
    const symbolt &symbol,
    const std::vector<expr2tc> &arguments);

  /** During static analysis, simulate the return values assignment to the
   *  given lhs at the end of the function execution.
   *  @param lhs Variable to take the (pointer) values of the returned value. */
  void do_end_function(const expr2tc &lhs);

  /** Determine the set of variables that expr refers to. The difference between
   *  this and get_value_set, is that this accumulates the set of variables
   *  /used/ in the expression, not the values they might point at. The primary
   *  use is, when one uses the address-of operator, and the operand may be
   *  a set of things, determine that set of things. An example:
   *    baz = &a->foo.bar[0]
   *  What does baz point at? It depends on what a points at, and a series of
   *  other expressions that must be interpreted. This method performs said
   *  interpretation, storing the results in a value set.
   *
   *  @param expr The expression to evaluate the reference set for.
   *  @param dest The expression list to store the results into.
   */
  void get_reference_set(const expr2tc &expr, value_setst::valuest &dest) const;

  /** "Internal" get_value_set method. Just the same as the other get_value_set
   *  method, but collects into an object_mapt instead of a list of exprs.
   *  @param expr The expression to evaluate the value set of.
   *  @param dest Destination value set object map to store the result into. */
  void get_value_set(const expr2tc &expr, object_mapt &dest) const;

  /** Recursive body of get_value_set.
   *  @param expr Expression to interpret and fetch value set for
   *  @param dest Destination object map to store pointed-at records in.
   *  @param suffix Cumulative suffix to attach to referred-to variables. See
   *         the documentation on @ref entryt for what the suffix means. As
   *         higher level expressions determine the suffix that a variable name
   *         gets, this must be passed down from higher levels (through this
   *         parameter).
   *  @param original_type Type of the top level expression. If any part of the
   *         interpreted expression isn't recognized, then an unknown2t expr is
   *         put in the value tracking set to represent the fact that
   *         interpretation failed, and it might point at something crazy.
   *  @param under_deref If true, treat the expression as occuring under a
   *         dereference operation. Otherwise treat it at free-standing.
   *         This only affects how constants are interpreted: if enabled, the
   *         expression 0 becomes a null_object2t reference in the value-set,
   *         while other constants are invalid2t/unknown2t; when disabled,
   *         constant expressions generate no references, except that a member
   *         of a constant aggregate is still selected, since navigating to it
   *         inserts nothing by itself.
   */
  /// Stop an operand whose set is only `unknown`, or only what an integer
  /// constant gets, from vetoing the other's; `unknown` moves into @p dest.
  /// See docs/design/pointer-integer-provenance.md.
  void retire_objectless_operand(
    object_mapt &op0_set,
    object_mapt &op1_set,
    object_mapt &dest) const;

  /** The entry point for the recursive value-set walk: memoises, then calls
   *  get_value_set_rec. Call this rather than the recursion itself -- a
   *  propagated multi-dimensional array reaches here as a DAG, and walking it
   *  unmemoised costs paths exponential in the number of stores it carries.
   *  The recursion is private so that cannot be bypassed. */
  void get_value_set_rec_cached(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type,
    bool under_deref = true) const;

private:
  /** get_value_set_rec for \p ifval: the union of its arms. */
  void get_if_value_set(
    const if2t &ifval,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type,
    bool under_deref) const;

  /** get_value_set_rec for a typecast or bitcast \p expr. */
  void get_cast_value_set(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type,
    bool under_deref) const;

  /** Record in \p o, whose offset into the struct \p object is known, the
   *  bytes of the array member of type \p array_type it is indexed into. */
  static void record_array_member(
    objectt &o,
    const expr2tc &object,
    const type2tc &array_type,
    const BigInt &element_size);

  /** What one get_value_set_rec_cached query contributed, keyed by its
   * arguments. Shared subexpressions make a value query a DAG walk, so without
   * this the walk costs paths exponential in the number of stores a propagated
   * array carries. The key's expr and type are held alongside the result so a
   * freed node's address cannot be recycled into a false hit. */
  using rec_cache_keyt =
    std::tuple<const expr2t *, std::string, const type2t *, bool>;
  using rec_cachet =
    std::map<rec_cache_keyt, std::tuple<expr2tc, type2tc, object_mapt>>;

  /** Owned by the outermost get_value_set_rec_cached call, and null outside
   * one, so nothing is carried across queries that `values` may have changed
   *  between. */
  mutable rec_cachet *rec_cache = nullptr;

  /** One step of the walk. Its own recursive calls go through
   *  get_value_set_rec_cached, which is what makes the memo effective. */
  void get_value_set_rec(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type,
    bool under_deref) const;

protected:
  /** The byte offset a constant operand of pointer arithmetic contributes,
   *  already signed by @p subtracting; nullopt when the operand is not a
   *  compile-time constant or its element size is not statically known. */
  std::optional<BigInt> constant_pointer_arith_offset(
    const expr2tc &non_ptr_op,
    const type2tc &subtype,
    bool subtracting) const;

  /** Fold @p total_offs into every object of @p pointer_expr_set, tracking
   *  alignment where the offset or the object's own offset is nondet, and
   *  store the results into @p dest. */
  void offset_pointer_arith_objects(
    const object_mapt &pointer_expr_set,
    const expr2tc &ptr_op,
    const std::optional<BigInt> &total_offs,
    object_mapt &dest) const;

  /** What @p sym points at: the values keyed under the path the read spells,
   *  falling back to the paths a union arm it crosses aliases. Returns whether
   *  anything was found. */
  bool get_symbol_value_set(
    const symbol2t &sym,
    const expr2tc &expr,
    const std::string &suffix,
    const type2tc &original_type,
    object_mapt &dest) const;

  /** The constant cases of get_value_set_rec: what a value reaches this code
   *  as once constant propagation has substituted it. */
  void get_constant_value_set(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type,
    bool under_deref) const;

  /** The two aggregate literals of get_constant_value_set. Each consumes the
   *  one suffix component naming the member it holds, since a literal has no
   *  suffixed symbol name for the symbol case to look up. */
  void get_constant_struct_value_set(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type,
    bool under_deref) const;

  void get_constant_union_value_set(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type) const;

  void get_byte_extract_value_set(
    const byte_extract2t &be,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type) const;

  /// The objects a pointer among the bytes of @p value, of type @p type and
  /// reached by @p suffix, may point to, with unknown offsets.
  void get_written_bytes_value_set(
    const expr2tc &value,
    const type2tc &type,
    const std::string &suffix,
    object_mapt &dest,
    const type2tc &original_type) const;

  /// Returns false, leaving dest alone, when no source member lies under
  /// the suffix.
  bool get_reshaped_aggregate_value_set(
    const byte_extract2t &be,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type) const;

  // Like get_value_set_rec, but dedicated to walking through the ireps that
  // are produced by pointer deref byte stitching
  void get_byte_stitching_value_set(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type) const;

  /** Internal get_reference_set method. Just the same as the other
   *  get_reference_set method, but collects into an object_mapt instead of a
   *  list of exprs.
   *  @param expr The expression to evaluate the reference set of.
   *  @param dest Destination value set object map to store results into. */
  void get_reference_set(const expr2tc &expr, object_mapt &dest) const
  {
    get_reference_set_rec(expr, dest);
  }

  /** Recursive implementation of get_reference_set.
   *  @param expr The (portion of the) expression we're evaluating the reference
   *         set of.
   *  @param dest Destination value set map to store results into. */
  void get_reference_set_rec(const expr2tc &expr, object_mapt &dest) const;

  /** Recursive assign method implementation -- descends through the left hand
   *  side looking for symbols to assign values to.
   *  @param lhs Left hand side expression that we're assigning value sets
   *         to.
   *  @param values_rhs The value set of the right hand side of the assignment,
   *         i.e. all the things the rhs points at.
   *  @param suffix Accumulated suffix of the lhs up to this point. See docs for
   *         @ref entryt and @get_value_set_rec_cached.
   *  @param add_to_sets See @ref assign. */
  void assign_rec(
    const expr2tc &lhs,
    const object_mapt &values_rhs,
    const std::string &suffix,
    bool add_to_sets);

  /** Mark dynamic objects as (possibly) deallocated, and thus invalid.
   *  Something to do with the black magic that allows the static analysis to
   *  deal with dynamically allocated memory.
   *  @param op Operand evaluating to the pointer to free. */
  void do_free(const expr2tc &op);

  /** Attempt to extract the member of an expression statically. If it's a
   *  chain of with's, or a constant struct, then pick out the actual expression
   *  value of the given struct component. If not, just formulate a member2t
   *  expression.
   *  @param src Structure type'd expr to extract a member from.
   *  @param component_name Name of the component to extract from src. */
  expr2tc make_member(const expr2tc &src, const irep_idt &component_name);

  static void obj_numbering_ref(unsigned int num);
  static void obj_numbering_deref(unsigned int num);

public:
  //********************************** Members
  //***********************************
  /** Location number of the instruction this value set is attached to;
   *  used to identify allocation sites for dynamic objects. */
  unsigned location_number;
  /** Object to assign numbers to objects -- i.e., the numbers in the map of
   *  a @ref object_mapt.
   *
   *  thread_local so concurrent symex threads (--k-induction-parallel)
   *  don't race on the same hash_numbering. Numbers only need to be
   *  consistent within a single goto_symex state's lifetime, and each
   *  symex thread owns its own state. */
  static thread_local object_numberingt object_numbering;

  /** Keys of the entries carry() has marked. */
  static thread_local std::unordered_set<std::string> carried;
  static thread_local object_number_numberingt obj_numbering_refset;

  /** Storage for all the value sets for all the variables in the program. See
   *  @ref entryt for the format of the string used as an index. */
  valuest values;

  /** Namespace for looking up types against. */
  const namespacet &ns;

  irep_idt xchg_name;
  unsigned long xchg_num;
};

// Exceptions

class vsa_not_implemented_exception : public std::exception
{
};

#endif
