#ifndef CPROVER_POINTER_ANALYSIS_DEREFERENCE_H
#define CPROVER_POINTER_ANALYSIS_DEREFERENCE_H

#include <pointer-analysis/value_sets.h>
#include <set>
#include <irep2/irep2_guard.h>
#include <util/symtab/namespace.h>
#include <util/config/options.h>

/** @file dereference.h
 *  Translates a dereference of a pointer into an expression for the value it
 *  reads or writes. A dereference is either a 'dereference2t' or an index whose
 *  base has pointer type.
 *
 *  The inputs are an expression containing the dereference and, through
 *  dereference_callbackt, the set of objects the pointer may point at.
 *
 *  The output is usually a chain of 'if' expressions whose guards select the
 *  data object the pointer points at in the solver's model. If the pointer
 *  points at something unknown, or dereferencing fails, it evaluates to a
 *  'failed symbol': a free variable that isn't used anywhere else.
 *
 *  The process also emits dereference assertions through dereference_callbackt.
 *  Their failure means that the dereference is invalid in some way and that its
 *  value is almost certainly a free variable. --no-pointer-check and
 *  --no-align-check disable assertions, but code modelled that way relies on
 *  undefined behavior.
 *
 *  There are four steps:
 *   1) Interpret the expression surrounding the dereference. Ternary operators
 *      and short-circuit logic decide whether the dereference is performed, and
 *      thus whether its assertions can fire. Identifying the index/member
 *      operations applied to it also simplifies the result.
 *   2) Collect the data objects the pointer may point at, with the offset and
 *      alignment of the access, and build a reference to each (step 3). Each
 *      reference has a guard that is true when the pointer points at that
 *      object; the guards combine the references into one 'if' chain.
 *   3) Reference building, which is most of the code. Given a data object and a
 *      possibly nondeterministic offset, create an expression of the desired
 *      type for the value at that offset.
 *   4) Assert that the access lies within the data object, has the correct
 *      alignment, and doesn't access padding bytes.
 *
 *  The byte layout of data objects comes only from 'type_byte_size', not from
 *  the underlying SMT objects: struct layout follows the target ABI, including
 *  packed structs. Accesses that cross field boundaries or are misaligned are
 *  handled by byte-stitching, plus alignment assertions where applicable.
 *
 *  When the offset is nondeterministic, the value set also tracks a minimum
 *  alignment that the offset is guaranteed to have. This reduces the number of
 *  cases to support, particularly when accessing array elements.
 *
 *  Some guidelines for the reference building code:
 *   * There are two kinds of offset: that of the pointer being dereferenced,
 *     and that added by the expression dereferencing it.
 *   * Member/index chains applied on top of a dereference (e.g.
 *     "foo->bar[baz]", which dereferences foo then applies a member and an
 *     index expr) are folded into a single bit offset (the "lexical
 *     offset"), so the scalar can be extracted directly instead of having
 *     to compute a reference to an intermediate struct or array.
 *   * Likewise, a reference to a struct is only built as a last resort, and is
 *     vigorously asserted against. The exception is an underlying byte array,
 *     which must be supported so that one can malloc memory for structures.
 *   * In the worst case (like an int access to a short array) the desired type
 *     is reconstructed from the object's byte representation, referred to as
 *     'stitching it together from bytes'.
 */

/** The dereference code's interface to its environment: supplies the objects a
 *  pointer may point at, and records assertions on the validity of the
 *  dereference.
 */
class dereference_callbackt
{
public:
  virtual ~dereference_callbackt() = default;

  /** Record an assertion for a dereference that does, or can, trigger undefined
   *  or illegal behavior.
   *  @param property Classification of the assertion being violated.
   *  @param msg Description of the reason for this assertion.
   *  @param guard Evaluates to true when this assertion has been violated.
   *  @param pointer The dereferenced pointer as the program states it, before
   *         any dereference in it is resolved; nil if there is none.
   */
  virtual void dereference_failure(
    const std::string &property,
    const std::string &msg,
    const guard2tc &guard,
    const expr2tc &pointer) = 0;

  virtual void dereference_assume(const guard2tc &guard) = 0;

  /** Called when a write may reach an object outside the value set of its
   *  pointer. The write is dropped where \p guard holds. */
  virtual void unresolved_write(const guard2tc &guard [[maybe_unused]])
  {
  }

  /** Fetch the set of values that the given pointer variable can point at.
   *  @param expr Pointer symbol to get the value set of.
   *  @param value_set A value set to store the output of this call into.
   */
  virtual void
  get_value_set(const expr2tc &expr, value_setst::valuest &value_set) = 0;

  /** Rename \p expr into the callback's current execution context. The
   *  symbolic-execution override substitutes the SSA names and recorded
   *  constants symex currently holds; the default does nothing.
   *
   *  Called on the index operands and nested pointers of dereference chains
   *  once their inner dereferences are resolved, so that one whose value symex
   *  knows folds to a constant and the access stays on the constant-offset path
   *  (see dereference_expr_nonscalar, #7311). One mentioning a symbol bound by
   *  an enclosing quantifier is excluded, as is the whole body of a quantifier
   *  whose binder names no symbol: the callback has no quantifier context and
   *  would substitute the like-named program variable's value.
   */
  virtual void rename(expr2tc &expr [[maybe_unused]])
  {
  }

  /** Turn the ptr_mem2t \p expr into the member access it selects.
   *  @return False, leaving \p expr as it was, if the member is not known. */
  virtual bool resolve_ptr_mem(expr2tc &expr [[maybe_unused]])
  {
    return false;
  }

  /** A scalar read through a pointer, with its operands renamed to their
   *  current values. */
  struct read_locationt
  {
    expr2tc pointer;
    expr2tc offset;
    type2tc type;

    bool operator==(const read_locationt &other) const
    {
      return pointer == other.pointer && offset == other.offset &&
             type == other.type;
    }
  };

  /** The value standing for \p location, which resolves to no known object, if
   *  it was read before and no write since may have changed it. The caller
   *  fills in a nil one (#5369).
   *  @return Null if reads of \p location must not share a value. */
  virtual expr2tc *
  unresolved_read(const read_locationt &location [[maybe_unused]])
  {
    return nullptr;
  }

  struct internal_item
  {
    expr2tc object;
    expr2tc offset;
    expr2tc guard;
  };

  virtual void dump_internal_state(
    const std::list<struct internal_item> &data [[maybe_unused]])
  {
  }

  /** Whether the l1 storage of variable \p sym is alive. That of a function
   *  local is not once its activation record has been left. */
  virtual bool is_live_variable(const expr2tc &sym) = 0;

  /** Whether writing live variable \p sym, whose type says
   *  `#immutable_binding`, through a pointer is still an error here. If the
   *  type names a symbol in `#immutable_while`, it is only while that symbol is
   *  live in its frame. */
  virtual bool is_immutable_now(const expr2tc &sym [[maybe_unused]])
  {
    return true;
  }
};

/** The expression dereference logic. Its results are returned to the caller or
 *  passed to the dereference_callbackt object. Apart from the failed-symbol
 *  counter, its members only provide context to the dereference in progress.
 */
class dereferencet
{
public:
  /** Primary constructor.
   *  @param _ns Namespace to make type lookups against
   *  @param _new_context Context to store new (failed) symbols in.
   *  @param _options Options to behave under (i.e., disable ptr checks etc).
   *  @param _dereference_callback Interface to the environment, see
   *         dereference_callbackt.
   */
  dereferencet(
    const namespacet &_ns,
    contextt &_new_context,
    const optionst &_options,
    dereference_callbackt &_dereference_callback)
    : ns(_ns),
      new_context(_new_context),
      options(_options),
      dereference_callback(_dereference_callback),
      block_assertions(false)
  {
    is_big_endian =
      (config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN);
  }

  virtual ~dereferencet() = default;

  /** The different ways in which a pointer may be accessed. */
  struct modet
  {
    enum : unsigned
    {
      READ,     /// The result of the expression is only read.
      WRITE,    /// The result of the expression will be written to.
      FREE,     /// The referred to object will be freed.
      INTERNAL, /// Calling code only wants the internal value-set data.
    } op : 2;

    /** Whether the access is known to be unaligned, as for structures annotated
     *  with `__attribute__((packed))`. */
    unsigned unaligned : 1;

    /** A write the program does not make: a contract's havoc of a target it
     *  may assign, which can be a const object the code never writes. */
    unsigned havoc : 1;

    /* Intentionally no comparison operators: comparing, e.g., an unaligned mode
     * with one of the (!unaligned) dereferencet::(READ|WRITE|FREE|INTERNAL)
     * constants would give counter-intuitive results. Use the predicates
     * below. */

    friend bool is_read(const modet &m)
    {
      return m.op == READ;
    }

    friend bool is_write(const modet &m)
    {
      return m.op == WRITE;
    }

    friend bool is_free(const modet &m)
    {
      return m.op == FREE;
    }

    friend bool is_internal(const modet &m)
    {
      return m.op == INTERNAL;
    }
  };

  static const constexpr modet READ = {modet::READ, false, false};
  static const constexpr modet WRITE = {modet::WRITE, false, false};
  static const constexpr modet FREE = {modet::FREE, false, false};
  static const constexpr modet INTERNAL = {modet::INTERNAL, false, false};
  static const constexpr modet HAVOC = {modet::WRITE, false, true};
  /// The caller havocs the objects it gets the internal value-set data of.
  static const constexpr modet INTERNAL_HAVOC = {modet::INTERNAL, false, true};

  /** Resolve, in place, every dereference contained anywhere in \p expr. Does
   *  nothing if there is none.
   *  @param expr The expression to be dereferenced.
   *  @param guard Guard to be added to any dereference failure assertions
   *         generated.
   *  @param mode The manner in which the result is accessed.
   */
  virtual void dereference_expr(expr2tc &expr, guard2tc &guard, modet mode);

  virtual expr2tc dereference(
    const expr2tc &dest,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    const expr2tc &extra_offset);

  /** Whether \p expr contains a dereference. */
  static bool has_dereference(const expr2tc &expr);

  /** Zero the failed-symbol counter. Called once per exploration from
   *  reachability_treet::setup_for_new_explore, so the equation is a function
   *  of (program, options) alone (R15). */
  static void reset_object_counter();

private:
  /** Namespace to perform type lookups against. */
  const namespacet &ns;
  /** Context in which to store new (failed) symbols that are generated. */
  contextt &new_context;
  /** Options from the command line. */
  const optionst &options;
  /** The callback object to funnel all interactions with the context through.*/
  dereference_callbackt &dereference_callback;
  /** The number of failed symbols generated, which makes their
   *  `symex::invalid_objectN` names unique. thread_local so parallel symex
   *  threads (--k-induction-parallel) don't race on it. */
  static thread_local unsigned invalid_counter;
  /** Whether the target is big endian, from config.ansi_c.endianess. */
  bool is_big_endian;
  /** The data build_reference_to would use, collected in INTERNAL mode instead
   *  of building references, and returned to the caller via the callback. */
  std::list<dereference_callbackt::internal_item> internal_items;
  /** Flag for discarding all assertions encoded. */
  bool block_assertions;
  /** The pointer being dereferenced, as dereference_failure() reports it. */
  expr2tc source_pointer;

  /** Resolve dereferences in an expression that affects the guard: an 'if', or
   *  logic that can be short-circuited.
   *  @param expr The expression that we're looking for dereferences in.
   *  @param guard The guard for evaluating this expression.
   *  @param mode The manner in which the result of this deref is accessed.
   */
  virtual void
  dereference_guard_expr(expr2tc &expr, guard2tc &guard, modet mode);

  /** Resolve dereferences in an address-of expression. The address of a
   *  dereference is usually just pointer arithmetic, which needs no actual
   *  dereference.
   *  @param expr Address-of expression we're attempting to handle.
   *  @param guard Guard of this expression being evaluated.
   *  @param mode The manner in which the result of this deref is accessed.
   */
  virtual void
  dereference_addrof_expr(expr2tc &expr, guard2tc &guard, modet mode);
  bool address_in_one_object(expr2tc &expr, const expr2tc &base);
  bool resolve_ptr_mem_steps(expr2tc &expr, guard2tc &guard, modet mode);

  /** Resolve an index/member chain on top of a dereference that evaluates to an
   *  array or struct. The offset selected by the whole chain, \p base, is
   *  passed to the dereference, which then builds a reference to the wanted
   *  field directly, with no intermediate struct or array references.
   *
   *  \p expr is modified to remove dereferences inside it, such as in
   *  `array[*ptr]`. The dereference may be performed with `mode.unaligned` set
   *  even if \p mode does not have it, when \p expr refers to a member of a
   *  packed structure.
   *
   *  @param expr The expression that we're resolving dereferences in.
   *  @param guard Guard of this expression being evaluated.
   *  @param mode The manner in which the result of this deref is accessed.
   *  @param base The expression matching the initial `expr` in this recursion.
   *  @return The result of the chain \p base, or nil if there is no
   *          dereference at the end of the chain.
   */
  virtual expr2tc dereference_expr_nonscalar(
    expr2tc &expr,
    guard2tc &guard,
    modet mode,
    const expr2tc &base);

  /** Resolve an access path whose steps were lifted out of a conditional,
   *  e.g. `(c ? *ra : *rb).x` rewritten to `c ? (*ra).x : (*rb).x`. Each arm
   *  is a complete path and is resolved under the condition selecting it, so
   *  a dereference failure in the arm not taken cannot fire (#6717).
   */
  expr2tc
  resolve_nonscalar_if(const expr2tc &expr, guard2tc &guard, modet mode);

  /** Record an alignment violation if a pointer is not aligned for accessing a
   *  value of the given type.
   *  @param mode Only aligned reads and writes are checked.
   *  @param type The type of the value being accessed, which determines the
   *         required alignment.
   *  @param deref_expr The pointer to be checked.
   *  @param guard The conditions under which the dereference occurs.
   *  @param what The points-to target being dereferenced.
   *  @param weak_target Whether the pointer may point into an object whose
   *         base is less aligned than the access; see has_weak_target().
   */
  void check_pointer_alignment(
    modet mode,
    const type2tc &type,
    const expr2tc &deref_expr,
    const guard2tc &guard,
    const expr2tc &what,
    bool weak_target);

  /** Whether an object in \p points_to_set has a base less aligned than an
   *  access of \p type needs, so that an offset alone decides nothing. */
  bool has_weak_target(
    const value_setst::valuest &points_to_set,
    const type2tc &type) const;

  /** The offset of pointer \p deref_expr, in bits, from the base of the object
   *  it points into. Used for alignment checks. */
  expr2tc create_pointer_offset_bits(const expr2tc &deref_expr);

  /** Check whether \p object, of an aggregate type, can be accessed as \p
   *  dereference_type, e.g. because its struct is a subclass of the desired
   *  one. May wrap \p object in a typecast.
   *  @return True if the types are compatible, possibly after the typecast.
   */
  bool dereference_type_compare(
    expr2tc &object,
    const type2tc &dereference_type) const;

  /** Create a new free symbol of type \p out_type, for a dereference that
   *  failed: a valid SMT formula is still needed for the relevant assertion
   *  failure to be reached. */
  expr2tc make_failed_symbol(const type2tc &out_type);

  /** The free value of an access through \p src that resolves to no known
   *  object: the one an earlier read of the same location got, if memory has
   *  not changed since. */
  expr2tc unresolved_value(
    const expr2tc &src,
    const expr2tc &lexical_offset,
    const type2tc &type,
    modet mode);

  /** Try to build a reference to a data object that a pointer may point at,
   *  possibly by stitching the result together from bytes.
   *  @param what The value-set entry: usually an object_descriptor2t holding
   *         the data object and the pointer's offset into it, otherwise an
   *         unknown2t or invalid2t. The object may have gratuitous index and
   *         member expressions on top of it.
   *  @param mode The manner in which the reference is going to be accessed.
   *  @param deref_expr The expression that is being dereferenced (i.e., the
   *         pointer variable or similar).
   *  @param type The desired outcome type from this dereference.
   *  @param guard The guard of this dereference occurring.
   *  @param lexical_offset Offset introduced by lexical expressions, i.e.
   *         indexes and member operations applied to a dereferenced struct or
   *         union.
   *  @param weak_target See has_weak_target().
   *  @param pointer_guard Output: true when the pointer points into the object
   *         in \p what.
   *  @return An expression that refers to the object in \p what, or nil if none
   *          could be built.
   */
  expr2tc build_reference_to(
    const expr2tc &what,
    modet mode,
    const expr2tc &deref_expr,
    const type2tc &type,
    const guard2tc &guard,
    const expr2tc &lexical_offset,
    bool weak_target,
    expr2tc &pointer_guard);

  /** Narrow \p value and \p final_offset to the subobject of the pointee
   *  type of \p deref_expr that the access lands in, when one is known. */
  void narrow_to_subobject(
    expr2tc &value,
    expr2tc &final_offset,
    const expr2tc &object_offset,
    const expr2tc &pointer_bits,
    const expr2tc &deref_expr,
    const expr2tc &lexical_offset,
    const guard2tc &guard);

  void deref_invalid_ptr(
    const expr2tc &deref_expr,
    const guard2tc &guard,
    modet mode,
    const expr2tc &resolved = expr2tc());

  void null_offset_check(
    const expr2tc &deref_expr,
    const value_setst::valuest &points_to_set,
    const guard2tc &guard,
    modet mode);

  static const expr2tc &get_symbol(const expr2tc &object);
  void bounds_check(
    const expr2tc &expr,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    const expr2tc &deref = expr2tc());
  void valid_check(const expr2tc &expr, const guard2tc &guard, modet mode);
  std::vector<expr2tc> extract_bytes(
    const expr2tc &object,
    unsigned int bytes,
    const expr2tc &offset) const;
  expr2tc stitch_together_from_byte_array(
    unsigned int num_bytes,
    const std::vector<expr2tc> &bytes);
  expr2tc stitch_together_from_byte_array(
    const type2tc &type,
    const expr2tc &byte_array,
    const expr2tc &offset_bits);
  void dereference_failure(
    const std::string &error_class,
    const std::string &error_name,
    const guard2tc &guard);
  void alignment_failure(const std::string &error_name, const guard2tc &guard);

  void bad_base_type_failure(
    const guard2tc &guard,
    const std::string &wants,
    const std::string &have);

  bool check_code_access(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  void check_data_obj_access(
    const expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  /** \p object is the object being accessed, or nil where the caller does not
   *  know it yet -- then the base is assumed to carry the access width, as it
   *  does for everything but a type that declines alignment. \p guards_access
   *  marks a claim the access itself relies on: the value read or written is
   *  only right when it holds. Only such claims are made when the producer
   *  asserts alignment itself (CBMC goto-binaries, #10892). */
  void check_alignment(
    BigInt minwidth,
    const expr2tc &offset,
    const guard2tc &guard,
    const expr2tc &object,
    bool guards_access = false);
  /** The alignment the address-space model guarantees the base of \p object's
   *  object, i.e. the assumption check_alignment() is entitled to make about
   *  everything below the offset it checks. */
  BigInt object_base_alignment(const expr2tc &object) const;

  /** What a dereference of \p deref_expr resolving to the value-set \p object
   *  accesses: an array member the value set named, or the base object. Sets
   *  \p start to the byte offset of the accessed object within its base. */
  expr2tc accessed_object(
    const expr2tc &object,
    const expr2tc &deref_expr,
    modet mode,
    expr2tc &start) const;
  unsigned int static compute_num_bytes_to_extract(
    const expr2tc &offset,
    unsigned long num_bits);
  static expr2tc extract_bits_from_byte_array(
    const expr2tc &value,
    const expr2tc &offset,
    unsigned long num_bits);

public:
  void build_reference_rec(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment = 0);

private:
  void construct_from_const_offset(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type);
  void construct_from_bytes(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type);
  void construct_from_dyn_offset(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type);
  void construct_from_const_struct_offset(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  bool byte_access_reads_struct_bits(
    const type2tc &struct_type,
    unsigned int access_sz) const;
  void construct_from_dyn_struct_offset(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    unsigned long alignment,
    modet mode,
    const expr2tc *failed_symbol = nullptr);
  /// Whether the member of struct \p value at \p field_offset gets no arm of
  /// its own; for a bit-field, adds to \p extract_list the arms of the
  /// accesses that start in it.
  bool skips_member(
    const expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    unsigned long alignment,
    modet mode,
    const BigInt &field_offset,
    const BigInt &field_size,
    std::list<std::pair<expr2tc, expr2tc>> &extract_list);
  /// Adds to \p extract_list an arm for each aligned \p offset in
  /// [\p first, \p field_end) at which a \p type access starts in struct
  /// \p value, read across the members it covers. Under integer encoding a
  /// store there fails instead.
  void add_arms_from(
    const expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    unsigned long alignment,
    modet mode,
    const BigInt &first,
    const BigInt &field_end,
    std::list<std::pair<expr2tc, expr2tc>> &extract_list);
  /// The byte at bit \p pos of struct \p value, assembled from the bit-field
  /// and padding members covering it.
  expr2tc bit_field_byte(const expr2tc &value, const BigInt &pos);
  /// The \p bits bits of struct \p value from bit \p start, each byte read
  /// from the members holding it so that a store touches no other member.
  expr2tc stitch_across_members(
    const expr2tc &value,
    const BigInt &start,
    unsigned int bits);
  /// The byte at bit \p pos of struct \p value, read from the whole-byte
  /// member holding it; nil if there is none.
  expr2tc byte_of_struct(const expr2tc &value, const BigInt &pos);
  /// The byte at bit \p pos of union \p value, read from the union whole.
  expr2tc byte_of_union(const expr2tc &value, const BigInt &pos);
  /// A \p type access at bit \p start of struct or union element \p index of
  /// \p array that ends in the next element, stitched from bytes of both; nil
  /// if it fits in one element.
  expr2tc stitch_across_elements(
    const expr2tc &array,
    const expr2tc &index,
    const BigInt &start,
    const type2tc &type);
  /// Wraps \p value in an arm for each aligned dynamic \p offset into element
  /// \p index of \p array at which a \p type access ends in the next element.
  void add_element_spanning_arms(
    expr2tc &value,
    const expr2tc &array,
    const expr2tc &index,
    const expr2tc &offset,
    const type2tc &type,
    unsigned long alignment,
    modet mode);
  BigInt spanning_step(
    const type2tc &type,
    const type2tc &container,
    unsigned long alignment,
    modet mode);
  void construct_from_multidir_array(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    unsigned long alignment,
    modet mode);
  void construct_struct_ref_from_const_offset_array(
    expr2tc &value,
    const expr2tc &offs,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment);
  void construct_struct_ref_from_const_offset(
    expr2tc &value,
    const expr2tc &offs,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  /** Build a struct or union of \p type from the members of \p value that lie
   *  at \p offset_bits onwards, one target member at a time (a union through
   *  its first member as wide as itself); nil if \p type is neither, does not
   *  fit in \p value, or a member cannot be built. */
  expr2tc construct_struct_from_members(
    const expr2tc &value,
    const BigInt &offset_bits,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  /** One member of construct_struct_from_members' result: \p member_type
   *  read from \p value at \p member_offs, or nil. */
  expr2tc construct_member_from_members(
    const expr2tc &value,
    const BigInt &member_offs,
    const type2tc &member_type,
    const guard2tc &guard,
    modet mode);
  void construct_struct_ref_from_dyn_offset(
    expr2tc &value,
    const expr2tc &offs,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  /** Add to \p output the struct or union of \p type rebuilt from the members
   *  of \p value at offset 0, as construct_struct_ref_from_const_offset does,
   *  guarded by \p offs being zero (#10891). */
  void add_rebuilt_struct_candidate(
    const expr2tc &value,
    const expr2tc &offs,
    const type2tc &type,
    const guard2tc &guard,
    const expr2tc &accuml_guard,
    modet mode,
    std::list<std::pair<expr2tc, expr2tc>> &output);
  /** Add to \p output the struct of \p type stitched from the bytes of
   *  \p value at \p offs, when \p value is an integer array: the struct may
   *  start inside one element and span several (#10891). */
  void add_stitched_struct_candidate(
    const expr2tc &value,
    const expr2tc &offs,
    const expr2tc &arr_size_in_bits,
    const type2tc &type,
    const guard2tc &guard,
    const expr2tc &accuml_guard,
    modet mode,
    std::list<std::pair<expr2tc, expr2tc>> &output);
  void construct_struct_ref_from_dyn_offs_rec(
    const expr2tc &value,
    const expr2tc &offs,
    const type2tc &type,
    const guard2tc &guard,
    const expr2tc &accuml_guard,
    modet mode,
    std::list<std::pair<expr2tc, expr2tc>> &output);
  void construct_struct_ref_from_dyn_offs_members(
    const expr2tc &value,
    const expr2tc &offs,
    const type2tc &type,
    const guard2tc &guard,
    const expr2tc &accuml_guard,
    modet mode,
    std::list<std::pair<expr2tc, expr2tc>> &output);
  void construct_struct_member_from_byte_array(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode);
  void construct_from_array(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment = 0);
  /// Builds a \p type access at \p elem_offset into element \p index of
  /// \p value, an array of structs or unions.
  void construct_from_struct_array(
    expr2tc &value,
    const expr2tc &offset,
    const expr2tc &index,
    const expr2tc &elem_offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment);
  /// Builds a vector or array destination; false for any other type.
  bool construct_value_ref(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment);
  void construct_lanes_ref(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment);
  void construct_array_ref(
    expr2tc &value,
    const expr2tc &offset,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    unsigned long alignment);
  class quantifier_scopet;

  /** Variables bound by quantifiers enclosing the expression currently being
   *  dereferenced, and how many of those quantifiers bind through a shape
   *  that names no variable we can identify. */
  std::multiset<irep_idt> quantifier_bound_vars;
  unsigned opaque_binders = 0;

  /** Resolve the dereferences in @p pointer, itself about to be dereferenced,
   *  and replace it by the address symex knows it to hold, if any. */
  void dereference_pointer(expr2tc &pointer, guard2tc &guard);

  /** True when @p expr mentions a symbol bound by an enclosing quantifier. */
  bool mentions_bound_var(const expr2tc &expr) const;

  /** True when the index fold may substitute the value symex holds for
   *  @p index. */
  bool may_fold_index(const expr2tc &index) const;

public:
  /** A static object defined with a const-qualified type; writing it is UB
   *  (C11 6.7.3p6). An extern declaration alone does not say how the object is
   *  defined. */
  static bool is_const_static(const symbolt &sym)
  {
    return sym.static_lifetime && !sym.is_extern && sym.is_const_qualified();
  }

  /** Whether @p object lies in a string literal (C11 6.4.5p7), a const static
   *  object or an immutable Rust binding, which only assignments by name
   *  initialise. */
  bool is_read_only(const expr2tc &object) const;

  /** Fail a write to @p object under @p guard when it is read-only. */
  void read_only_write_check(const expr2tc &object, const guard2tc &guard);

  void set_block_assertions()
  {
    block_assertions = true;
  }
};

#endif
