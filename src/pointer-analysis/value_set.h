#ifndef CPROVER_POINTER_ANALYSIS_VALUE_SET_H
#define CPROVER_POINTER_ANALYSIS_VALUE_SET_H

#include <tuple>
#include <map>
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
 *  The values in a value set are /references/ to /objects/, with additional
 *  data about each reference. Any level 1 renamed variable is such an object,
 *  so a set of them can say what a pointer points at.
 *
 *  A value_sett maps each (l1) pointer variable to the set of data objects it
 *  may point at. During symbolic execution every assignment is interpreted: the
 *  objects its right hand side may refer to are recorded for the left hand side
 *  variable. Phi nodes merge the mappings of each pointer variable.
 *
 *  A static analysis also uses value_sett, to compute what all (l0) variables
 *  /might/ point at in the code under test. It uses the same mapping and
 *  interpretation code, plus a fixedpoint computation (elsewhere) and some
 *  black magic that attempts to track dynamically allocated memory statically.
 *
 *  The main data element is the map 'values', from l1 variable names to
 *  records of the objects they may point at. Data objects are numbered through
 *  the thread-local static value_sett::object_numbering. The primary interfaces
 *  are 'assign', which interprets an assignment, and 'get_value_set', which
 *  returns the set of things an expression might point at.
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

  /** What is known about one reference to an object, stored in an object_mapt
   *  under the number of that object: how far into the object the reference
   *  points or, if that can't be determined statically and must be evaluated at
   *  solver time, its alignment. */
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
    /** Whether the reference has a fixed offset into the object, held in the
     *  offset field. If not, the offset isn't statically known and must be
     *  handled at solver time. */
    bool offset_is_set;
    /** When offset_is_set is false, the alignment the offset is known to have,
     *  e.g. that a pointer into an array is aligned to the element edges.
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

  /** A value set: maps the number of each object referred to, an index into
   *  value_sett::object_numbering, to the data about that reference. */
  typedef std::unordered_map<unsigned, objectt> object_mapt;
  class object_map_dt
  {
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

  /** The value set of one variable: its identity, and the objects it may point
   *  at with their offset data.
   *
   *  Stored in value_sett::values under the 'identifier' field concatenated
   *  with the 'suffix' field.
   */
  struct entryt
  {
    /** The objects this variable can point at, with their offset data. */
    object_mapt object_map;
    /** The L1 name of the pointer variable that's doing the pointing. */
    std::string identifier;
    /** Says which pointer within the L1 variable this record is for, as an
     *  array or struct may contain several: e.g. '.ptr' for the ptr field of a
     *  struct, or '[]' for an array of pointers, whose elements are not tracked
     *  individually. */
    std::string suffix;

    entryt() = default;

    entryt(std::string _identifier, const std::string &_suffix)
      : identifier(std::move(_identifier)), suffix(_suffix)
    {
    }

    /* Lets immer::diff compare entries of the persistent map. Only invoked on
     * those it cannot skip by pointer identity, i.e. the divergent leaves. */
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

  /** The greatest alignment, in bytes, that an offset into e is assumed to
   *  guarantee: e.g. an offset of 404 into an array of 4-byte integers
   *  guarantees 4 bytes, not 404.
   *
   *  For arrays, this is the element size, or 1 if the elements have no size.
   *  For anything else it is 8.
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

    // Find the largest power of two, up to 8, that divides the offset.
    unsigned int max_align = 8;
    do
    {
      // Always exits when the alignment reaches 1.
      if ((m % max_align) == 0)
        return max_align;
      max_align /= 2;
    } while (true);
  }

  /** Convert an object map element to an object_descriptor2t, or to the
   *  unknown / invalid expression it stands for. */
  expr2tc
  to_expr(object_mapt::const_iterator it, bool name_array_member = false) const;

  /** Insert the record \p it into \p dest, unless \p dest already has one for
   *  the same object. */
  void set(object_mapt &dest, object_mapt::const_iterator it) const
  {
    // Fetch/insert iterator
    std::pair<object_mapt::iterator, bool> res =
      dest.insert(object_mapt::value_type(it->first, it->second));

    // Only freshly inserted elements get here, where this is a no-op.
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

  /** Insert an object record into an object map; the other overloads all end up
   *  here. If the map already has a record for the same object with a different
   *  offset, the merged offset becomes nondeterministic, with the smaller of
   *  the two alignments, for the SMT solver to work out.
   *
   *  @param dest The object map to insert this record into.
   *  @param n The number of the object being referred to, in
   *         value_sett::object_numbering.
   *  @param object The offset data for the pointer record being inserted.
   *  @return True when dest has been modified.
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

      // Old offset unset; new offset set. Take the minimum of the old alignment
      // and that of the new offset.
      unsigned int new_alignment = offset2align(expr_obj, object.offset);
      old.offset_alignment = std::min(old.offset_alignment, new_alignment);
      return member_lost || !(old.offset_alignment == oldalign);
    }

    // Old offset is set; new isn't.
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

  /** Remove a value set, unless carry() has marked it.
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

  /** Get the set of things that the value of an expression might point at. For
   *  example, `foo + 2` gives everything 'foo' points at, with each known
   *  offset adjusted by the addition (nondeterministic ones stay so), and
   *  `nondet_bool() ? foo : bar` gives everything foo and bar point at.
   *
   *  Also looks through dereferences and address-of operators.
   *
   *  @param expr The expression to evaluate and determine the set of values
   *         it points to.
   *  @param dest A list to store pointed-at object expressions into.
   *  @param name_array_member Whether to name the array member a pointer with
   *         an unknown offset stays in, instead of the whole object.
   */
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
   *  overwhelming majority of calls, so skip the concatenation then. */
  static irep_idt entry_key(const entryt &e)
  {
    if (e.suffix.empty())
      return e.identifier;
    return concat_key(e.identifier, e.suffix);
  }

  /** Ensure a record exists for the given entry, without changing an
   *  existing one. */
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
    // Don't copy the old object_map off `cur` unless it is merged into.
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

  /** `identifier + suffix`, built in a single pre-sized buffer to avoid a
   *  temporary. */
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

  /** Write the value set's textual representation to \p out. */
  void output(std::ostream &out) const;

  /** Log a textual representation of the value set, for debugging. */
  void dump() const;

  /** Merge all the pointer records in src into dest.
   *  @return True when dest has been modified. */
  bool make_union(object_mapt &dest, const object_mapt &src) const;

  /** Merge the given value sets into this object's.
   *  @param new_values Stored set of value sets to merge into this object.
   *  @param keepnew If true, also add the entries this object has no record
   *         for; otherwise only those of dynamic objects and return values are
   *         added.
   *  @return True if a modification occurs. */
  bool make_union(const valuest &new_values, bool keepnew = false);

  bool make_union(const value_sett &new_values, bool keepnew = false)
  {
    return make_union(new_values.values, keepnew);
  }

  /** Interpret a code statement during static analysis, sending any assignment
   *  in it to the assign method. */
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

  /** Interpret a function call during static analysis: assign the arguments to
   *  the parameters of the target function.
   *  @param symbol Symbol of the function to bind arguments into.
   *  @param arguments Argument expressions, whose value sets are merged into
   *         those of the corresponding parameters. */
  void do_function_call(
    const symbolt &symbol,
    const std::vector<expr2tc> &arguments);

  /** During static analysis, assign the return value to the given lhs at the
   *  end of the function execution.
   *  @param lhs Variable to take the (pointer) values of the returned value. */
  void do_end_function(const expr2tc &lhs);

  /** Determine the set of objects that an l-value refers to. Unlike
   *  get_value_set, this gives the objects /designated/ by the expression, not
   *  those its value might point at. Its primary use is the operand of an
   *  address-of operator. For example, in
   *    baz = &a->foo.bar[0]
   *  what baz points at depends on what a points at, and on the member and
   *  index expressions applied to it.
   *
   *  @param expr The expression to evaluate the reference set for.
   *  @param dest The expression list to store the results into.
   */
  void get_reference_set(const expr2tc &expr, value_setst::valuest &dest) const;

  /** As the other get_value_set, but collects into an object_mapt instead of a
   *  list of exprs.
   *  @param expr The expression to evaluate the value set of.
   *  @param dest Destination value set object map to store the result into. */
  void get_value_set(const expr2tc &expr, object_mapt &dest) const;

  /// Stop an operand whose set is only `unknown`, or only what an integer
  /// constant gets, from vetoing the other's; `unknown` moves into @p dest.
  /// See docs/design/pointer-integer-provenance.md.
  void retire_objectless_operand(
    object_mapt &op0_set,
    object_mapt &op1_set,
    object_mapt &dest) const;

  /** The entry point for the recursive value-set walk: memoises, then calls
   *  get_value_set_rec. That one is private so that the memo cannot be
   *  bypassed: a propagated multi-dimensional array reaches here as a DAG, and
   *  walking it unmemoised costs paths exponential in the number of stores it
   *  carries.
   *  @param expr Expression to interpret and fetch value set for
   *  @param dest Destination object map to store pointed-at records in.
   *  @param suffix Suffix to attach to referred-to variables, accumulated from
   *         the higher level expressions. See @ref entryt for what it means.
   *  @param original_type Type of the top level expression, given to the
   *         unknown2t inserted for any part that isn't recognized.
   *  @param under_deref If true, treat the expression as occurring under a
   *         dereference operation. Otherwise treat it as free-standing.
   *         This only affects how constants are interpreted: if enabled, the
   *         expression 0 becomes a null_object2t reference in the value-set,
   *         while other constants are invalid2t/unknown2t; when disabled,
   *         constant expressions generate no references, except that a member
   *         of a constant aggregate is still selected, since navigating to it
   *         inserts nothing by itself.
   */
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
   *  arguments. The key's expr and type are held alongside the result so a
   *  freed node's address cannot be recycled into a false hit. */
  using rec_cache_keyt =
    std::tuple<const expr2t *, std::string, const type2t *, bool>;
  using rec_cachet =
    std::map<rec_cache_keyt, std::tuple<expr2tc, type2tc, object_mapt>>;

  /** Owned by the outermost get_value_set_rec_cached call, and null outside
   *  one, so nothing is carried across queries that `values` may have changed
   *  between. */
  mutable rec_cachet *rec_cache = nullptr;

  /** One step of the walk; it recurses through get_value_set_rec_cached. */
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

  /** Value set of the union member last written. A read of one member asks for
   *  every member, so the suffix may not fit this one: also take all that it
   *  holds (#14423). */
  void get_union_arm_value_set(
    const expr2tc &arm,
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

  // As get_value_set_rec, for the ireps that pointer deref byte stitching
  // produces.
  void get_byte_stitching_value_set(
    const expr2tc &expr,
    object_mapt &dest,
    const std::string &suffix,
    const type2tc &original_type) const;

  /** As the other get_reference_set, but collects into an object_mapt instead
   *  of a list of exprs. */
  void get_reference_set(const expr2tc &expr, object_mapt &dest) const
  {
    get_reference_set_rec(expr, dest);
  }

  /** Recursive implementation of get_reference_set. */
  void get_reference_set_rec(const expr2tc &expr, object_mapt &dest) const;

  /** Recursive implementation of assign: descends through the left hand side
   *  looking for symbols to assign values to.
   *  @param lhs Left hand side expression that we're assigning value sets
   *         to.
   *  @param values_rhs All the things the right hand side points at.
   *  @param suffix Accumulated suffix of the lhs up to this point. See @ref
   *         entryt.
   *  @param add_to_sets See @ref assign. */
  void assign_rec(
    const expr2tc &lhs,
    const object_mapt &values_rhs,
    const std::string &suffix,
    bool add_to_sets);

  /** Mark the dynamic objects that pointer \p op may point at as possibly
   *  deallocated. Part of the static analysis' tracking of dynamically
   *  allocated memory. */
  void do_free(const expr2tc &op);

  /** The value of member \p component_name of \p src, which has struct or union
   *  type: picked out of a chain of with's or a constant if possible, otherwise
   *  a member2t. Nil if the member cannot be determined. */
  expr2tc make_member(const expr2tc &src, const irep_idt &component_name);

  static void obj_numbering_ref(unsigned int num);
  static void obj_numbering_deref(unsigned int num);

public:
  //********************************** Members
  //***********************************
  /** Location number of the instruction this value set is attached to;
   *  used to identify allocation sites for dynamic objects. */
  unsigned location_number;
  /** Assigns the numbers that identify objects in an @ref object_mapt.
   *
   *  thread_local so concurrent symex threads (--k-induction-parallel)
   *  don't race on it. Numbers only need to be consistent within a single
   *  goto_symex state's lifetime, and each symex thread owns its own state. */
  static thread_local object_numberingt object_numbering;

  /** Keys of the entries carry() has marked. */
  static thread_local std::unordered_set<std::string> carried;
  static thread_local object_number_numberingt obj_numbering_refset;

  /** The value sets of all variables. See @ref entryt for the keys. */
  valuest values;

  /** Namespace for looking up types against. */
  const namespacet &ns;

  irep_idt xchg_name;
  unsigned long xchg_num;
};

// Exceptions

class vsa_not_implemented_exception
{
};

#endif
