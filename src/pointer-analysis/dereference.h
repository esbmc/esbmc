#ifndef CPROVER_POINTER_ANALYSIS_DEREFERENCE_H
#define CPROVER_POINTER_ANALYSIS_DEREFERENCE_H

#include <pointer-analysis/value_sets.h>
#include <set>
#include <util/irep/expr.h>
#include <irep2/irep2_guard.h>
#include <util/symtab/namespace.h>
#include <util/config/options.h>

/** @file dereference.h
 *  The dereferencing code's purpose is to take a symbol with pointer type that
 *  is being dereferenced, and translate it to an expression representing the
 *  values it read or wrote to/from. Note that dereferences can be
 *  'dereference2t' expressions, or indexes that have a base with pointer type.
 *
 *  The inputs to this process are an expression that contains a dereference
 *  that is to be translated, and a value_sett object that contains the set of
 *  references that pointers may point at.
 *
 *  The output is an expression referring that nondeterministically evaluates
 *  to the piece of data that the dereference points at. This (usually) takes
 *  the shape of a large chain of 'if' expressions, with appropriate guards to
 *  switch between which data object the pointer points at, according to the
 *  model that the SAT solver is building. If the pointer points at something
 *  unknown (or dereferencing fails), then it evalates to a 'failed symbol', a
 *  free variable that isn't used anywhere else.
 *
 *  The dereferencing process also outputs a series of dereference assertions,
 *  the failure of which indicate that the dereference performed is invalid in
 *  some way, and that the data used  (almost certainly) ends up being a free
 *  variablea free variable. These are recorded by calling methods in the
 *  dereference_callbackt object. Assertions can be disabled with the
 *  --no-pointer-check and --no-align-check options, but code modelled then
 *  relies on undefined behavior.
 *
 *  There are four steps to the dereferencing process:
 *   1) Interpretation of the expression surrounding the dereference. The
 *      presence of tertiary operators, short-circuit logic and so forth can
 *      affect whether a dereference is performed, and thus whether assertions
 *      fire. Identifying index/member operations applied also helps to simplify
 *      the resulting dereference.
 *   2) Collect data objects that the dereferenced pointer points at, the offset
 *      an alignment they're accessed with, and have references to each built
 *      (part 3). Each built reference comes with a guard that is true when the
 *      pointer variable points at that data object, which are used to combine
 *      all referred to objects into one object (as a gigantic 'if' chain).
 *   3) Reference building -- this is where all the dirty work is. Given a data
 *      object, and a (possibly nondeterminstic) offset, this code must create
 *      an expression that evaluates to the value in the data object, at the
 *      given offset, with the desired type of this dereference.
 *   4) Assertions: We encode assertion that the offset being accessed lies
 *      withing the data object being referred to, but also that the access has
 *      the correct alignment, and doesn't access padding bytes.
 *
 *  A particular point of interest is the byte layout of the data objects we're
 *  dealing with. The underlying SMT objects mean nothing during byte
 *  addressing, only the code in 'type_byte_size' is relevant: struct layout
 *  follows the target ABI (including packed structs). Accesses that cross
 *  field boundaries or are misaligned are handled by byte-stitching, plus
 *  alignment assertions where applicable.
 *
 *  The value set tracking code also maintains a 'minimum alignment' piece of
 *  data when the offset is nondeterministic, guarenteeing that the offset used
 *  will be aligned to at least that many bytes. This allows for reducing the
 *  number of behaviors we have to support when dereferencing, particularly
 *  useful when accessing array elements.
 *
 *  The majority of code is in the reference building stuff. It would be aimless
 *  to document all it's ecentricities, but here are a few guidelines:
 *   * There are two different flavours of offsets, the offset of the pointer
 *     being dereferenced, and the offset caused by the expression that's
 *     dereferencing it.
 *   * Member/index chains applied on top of a dereference (e.g.
 *     "foo->bar[baz]", which dereferences foo then applies a member and an
 *     index expr) are folded into a single bit offset (the "lexical
 *     offset"), so the scalar can be extracted directly instead of having
 *     to compute a reference to an intermediate struct or array.
 *   * In that vein, building a reference to a struct only happens as a last
 *     resort, and is vigorously asserted against. An exception to this rule
 *     is when the underlying object is a byte array: we have to support this
 *     so that one can malloc memory for structure objects.
 *   * Sometimes in the worst case scenario, we're unable to access a data
 *     object in any sane way (like an int access to a short array), and end up
 *     needing to reconstruct the desired type from the byte representation.
 *     This tends to get referred to as 'stitching it together from bytes'.
 */

/** Class providing interface to value set tracking code.
 *  This class allows dereference code to get more data out of the environment
 *  in which it is dereferencing, fetching the set of values that a pointer
 *  points at, and also encoding any assertions that occur regarding the
 * validity of the dereference.
 */
class dereference_callbackt
{
public:
  virtual ~dereference_callbackt() = default;

  /** Encode a dereference failure assertion. If a dereference does, or can
   *  trigger undefined or illegal behavior, then this method is called to
   *  record it so that it can be asserted against.
   *  @param property Classification of the assertion being violated.
   *  @param msg Description of the reason for this assertion.
   *  @param guard Guard for this assertion -- evaluates to true whe this
   *         assertion has been violated.
   *  @param pointer The dereferenced pointer as the program states it, before
   *         any dereference in it is resolved; nil if there is none.
   */
  virtual void dereference_failure(
    const std::string &property,
    const std::string &msg,
    const guard2tc &guard,
    const expr2tc &pointer) = 0;

  virtual void dereference_assume(const guard2tc &guard) = 0;

  /** Fetch the set of values that the given pointer variable can point at.
   *  @param expr Pointer symbol to get the value set of.
   *  @param value_set A value set to store the output of this call into.
   */
  virtual void
  get_value_set(const expr2tc &expr, value_setst::valuest &value_set) = 0;

  /** The objects \p expr can point at, with no side effect on the program
   *  (get_value_set may assume them during an inductive step). */
  virtual void
  points_to(const expr2tc &expr, value_setst::valuest &value_set) = 0;

  /** Check whether a failed symbol already exists for the given symbol.
   *  This is legacy, and will be removed at some point soon. */
  virtual bool
  has_failed_symbol(const expr2tc &expr, const symbolt *&symbol) = 0;

  /** Rename the given expression into the callback's current execution
   *  context. The default implementation is a no-op; the symbolic-execution
   *  override substitutes the SSA names and recorded constants symex
   *  currently holds. Called on the index operands of dereference chains once
   *  their inner dereferences are resolved, so an index whose value symex
   *  knows folds to a constant and the access stays on the constant-offset
   *  path (see dereference_expr_nonscalar, #7311). Indices mentioning a
   *  symbol bound by an enclosing quantifier are excluded, as is the whole
   *  body of a quantifier whose binder names no symbol: the callback has no
   *  quantifier context and would substitute the like-named program
   *  variable's value.
   *  @param expr An expression to be renamed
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

  /** Determine whether variable is "alive".
   *  For function-local variable symbols, determine whether or not a pointer
   *  to the corresponding l1 storage is considered live: if the
   *  corresponding activation record has been left, then it isn't.
   *  @param sym Symbol to check validity of.
   *  @return True if variable is alive
   *  */
  virtual bool is_live_variable(const expr2tc &sym) = 0;

  /** Determine whether a live variable whose type says `#immutable_binding` is
   *  still immutable here. If the type names a symbol in `#immutable_while`,
   *  the variable is immutable only while that symbol is live in its frame.
   *  @param sym Symbol of the variable.
   *  @return True if writing the variable through a pointer is an error
   *  */
  virtual bool is_immutable_now(const expr2tc &sym [[maybe_unused]])
  {
    return true;
  }
};

/** Class containing expression dereference logic.
 *  This class doesn't actually store any state, in that all the side-effects
 *  of what it does are either returned to the caller, or passed through the
 *  dereference_callbackt object's virtual methods. Members of this class only
 *  exist to provide context to the dereference being performed.
 */
class dereferencet
{
public:
  /** Primary constructor.
   *  @param _ns Namespace to make type lookups against
   *  @param _new_context Context to store new (failed) symbols in.
   *  @param _options Options to behave under (i.e., disable ptr checks etc).
   *  @param _dereference_callback Callback object to invoke when we need
   *         external information or otherwise need to interacte with the
   *         context.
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

    /**
     * Whether the access is performed in a non-standard, known-unaligned way
     * as for, e.g., structures annotated with `__attribute__((packed))`.
     */
    unsigned unaligned : 1;

    /** A write the program does not make: a contract's havoc of a target it
     *  may assign, which can be a const object the code never writes. */
    unsigned havoc : 1;

    /* Intentionally provide no comparison operators in order to avoid counter-
     * intuitive results when comparing, e.g., an unaligned mode with one of
     * the (!unaligned) dereferencet::(READ|WRITE|FREE|INTERNAL) constants.
     *
     * For that the below predicates exist. */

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

  /** Take an expression and dereference it.
   *  This will descend through the whole of the expression given, and
   *  dereference any dereferences contained within it. The given expr will
   *  be modified in place. It also doesn't necessarily have to contain a
   *  dereference at all (in which case nothing will happen), or start at a
   *  relevant part of the expression, as this method will recurse through the
   *  whole thing.
   *  @param expr The expression to be dereferenced.
   *  @param guard Guard to be added to any dereference failure assertions
   *         generated.
   *  @param The way in which this dereference is being accessed. Only affects
   *         the assertions that are generated.
   */
  virtual void dereference_expr(expr2tc &expr, guard2tc &guard, modet mode);

  virtual expr2tc dereference(
    const expr2tc &dest,
    const type2tc &type,
    const guard2tc &guard,
    modet mode,
    const expr2tc &extra_offset);

  /** Does the given expression have a dereference in it somewhere?
   *  @param expr The expression to check for existence of a dereference.
   *  @return True when the given expression does have a dereference.
   */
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
  /** The number of failed symbols that we've generated (they're numbered
   *  individually. thread_local so parallel symex threads
   *  (--k-induction-parallel) don't race when minting unique
   *  `symex::invalid_objectN` names. */
  static thread_local unsigned invalid_counter;
  /** Whether or not we're operating in a big endian environment. Value for this
   *  is taken from config.ansi_c.endianness. */
  bool is_big_endian;
  /** List of internal state items -- these contain all the data of interest
   *  to build_reference_to, but in INTERNAL mode we skip the construction
   *  of a reference, and instead return the data to the caller via the
   *  callback. */
  std::list<dereference_callbackt::internal_item> internal_items;
  /** Flag for discarding all assertions encoded. */
  bool block_assertions;
  /** The pointer being dereferenced, as dereference_failure() reports it. */
  expr2tc source_pointer;

  /** Interpret an expression that modifies the guard. i.e., an 'if' or a
   *  piece of logic that can be short-circuited.
   *  @param expr The expression that we're looking for dereferences in.
   *  @param guard The guard for evaluating this expression.
   *  @param mode The manner in which the result of this deref is accessed.
   */
  virtual void
  dereference_guard_expr(expr2tc &expr, guard2tc &guard, modet mode);

  /** Interpret an address-of expression. There's the potential that it's just
   *  taking the address of a dereference, which just evaluates to some pointer
   *  arithemtic, and thus can be handled without actually dereferencing.
   *  @param expr Address-of expression we're attempting to handle.
   *  @param guard Guard of this expression being evaluated.
   *  @param mode The manner iin which the result of this deref is accessed.
   */
  virtual void
  dereference_addrof_expr(expr2tc &expr, guard2tc &guard, modet mode);
  bool address_in_one_object(expr2tc &expr, const expr2tc &base);
  bool resolve_ptr_mem_steps(expr2tc &expr, guard2tc &guard, modet mode);

  /** Interpret an expression that accesses a nonscalar type. This means that
   *  it's an index or member (or some other glue expr) on top of a dereference
   *  that evaluates to an array or struct. This code tracks all of these
   *  index/member expressions, and supplies it to other dereference code, so
   *  that we can directly build a reference to the field this expr wants by
   *  the offset selected by the `base` expression. This means that we don't
   *  have to build any intermediate struct or array references, which is
   *  beneficial.
   *
   *  Note that `expr` is modified in order to remove dereferences such as for
   *  `array[*ptr]`. On success the result of the member/index chain `base` with
   *  a dereference at the end is returned. Otherwise the empty expr2tc() is
   *  returned to indicate that there was no dereference at the end of the
   *  index/member chain.
   *
   *  A dereference at the end of the chain may be performed with
   *  `mode.unaligned` set even if `mode` as passed to this function does not
   *  have it. This happens in case `expr` refers to a member of a packed
   *  structure.
   *
   *  @param expr The expression that we're resolving dereferences in.
   *  @param guard Guard of this expression being evaluated.
   *  @param mode The manner in which the result of this deref is accessed.
   *  @param base The expression matching the initial `expr` in this recursion.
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

  /** Check whether the given pointer expression satisfies the alignment
   *  requirements for accessing a value of the specified type. This uses the
   *  type's size to determine the required alignment (in bits) and verifies
   *  that the pointer offset is an integer multiple of that alignment. If the
   *  pointer is misaligned, an alignment violation is recorded.
   *  @param mode The dereference mode (read or write) to determine whether
   *         alignment checks should be applied.
   *  @param type The type of the value being accessed; used to determine the
   *         required alignment.
   *  @param deref_expr The pointer expression to be checked, which may be a
   *         constant or symbolic pointer.
   *  @param guard A guard expression representing the execution conditions
   *         under which the dereference occurs; violations are only triggered
   *         when the guard holds.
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

  /** Construct an expression representing the pointer's offset, in bits, from
   *  the base of the containing object. This is used for alignment checking
   *  and uses the existing `pointer_offset2tc` mechanism to
   *  extract the byte offset and then converts it to bits.
   *  @param deref_expr The pointer expression from which to extract the offset;
   *         may be a constant integer, a typecast of a constant integer, or a
   *         symbolic pointer.
   *  @return An expression of integer type representing the pointer offset in
   *          bits, suitable for use in alignment checks.
   */
  expr2tc create_pointer_offset_bits(const expr2tc &deref_expr);

  /** Check whether an (aggregate) type is compatible with the desired
   *  dereference type. This looks at various things, such as whether the given
   *  struct is a subclass of the desired type, and inserts typecasts as
   *  appropriate.
   *  @param object An object with an aggregate type, that we're checking to
   *         see whether it's compatible with the desired type.
   *  @param dereference_type The desired type.
   *  @return True if the types are compatible, possibly after typecast applied.
   */
  bool dereference_type_compare(
    expr2tc &object,
    const type2tc &dereference_type) const;

  /** Create a new, free, symbol of the given type. This happens when we've
   *  failed to dereference for some reason, but we still need to build a valid
   *  SMT formula so that the relevant assertion failure can be reached.
   *  @param out_type The type of the failed symbol to create.
   *  @return The new, free variable.
   */
  expr2tc make_failed_symbol(const type2tc &out_type);

  /** The free value of an access through \p src that resolves to no known
   *  object: the one an earlier read of the same location got, if memory has
   *  not changed since. */
  expr2tc unresolved_value(
    const expr2tc &src,
    const expr2tc &lexical_offset,
    const type2tc &type,
    modet mode);

  /** Try to build a reference to a data object. When we have a data object that
   *  a pointer (might) point at and need an expression to access it, this
   *  performs the require juggling. Some very strange approaches may come out
   *  of this (such as stitching together the result from bytes). It may also
   *  just completely fail and return a nil expression.
   *  Almost all of the time, the base data object and the offset into it from
   *  the dereferenced variable are stored in the 'what' parameter, as an
   *  object_descriptor2t.
   *  @param what The data object we're accessing. Possibly an unknown2t or
   *         invalid2t, but more frequently an object_descriptor2t. As this
   *         comes directly from the value set code, the base object might have
   *         some gratuitous index and member expressions on top of it.
   *  @param mode The manner in which the reference is going to be accessed.
   *  @param deref_expr The expression that is being dereferenced (i.e., the
   *         pointer variable or similar).
   *  @param type The desired outcome type from this dereference.
   *  @param guard The guard of this dereference occuring.
   *  @param lexical_offset Offset introduced by lexical expressions, i.e.
   *         indexes and member operations applied to a dereferenced struct or
   *         union.
   *  @param pointer_guard Output expression: this is set to be the guard
   *         against the pointer variable being the same object as the referred
   *         to type.
   *  @return If successful, an expression that refers to the object in 'what'.
   *          Otherwise, a nil expression.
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
    return sym.static_lifetime && !sym.is_extern &&
           sym.get_type().cmt_constant();
  }

  /** Whether @p object lies in a string literal (C11 6.4.5p7), a const static
   *  object or an immutable Rust binding, which only assignments by name
   *  initialise. */
  bool is_read_only(const expr2tc &object) const;

  /** Fail a write to @p object under @p guard when it is read-only. */
  void read_only_write_check(const expr2tc &object, const guard2tc &guard);

  void set_block_assertions(void)
  {
    block_assertions = true;
  }
};

#endif
