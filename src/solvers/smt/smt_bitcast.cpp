#include <solvers/smt/smt_solver.h>
#include <solvers/smt/fp/ir_ieee_conv.h>
#include <util/expr/type_byte_size.h>
#include <algorithm>
#include <functional>
#include <map>

/**
 * Constructs the tree-like concatenation of expressions from a sequence.
 *
 * Invokes `extract` for each index in [start,start+n) and concatenates the
 * results to one expression, which is is returned. The expression forms a
 * binary tree of minimal height with the `extract(i)` expressions at its
 * leaves and `concat2t` expressions otherwise.
 *
 * For each valid index `i` in the above range, `extract(i)` should return the
 * `i`ths sub-expression to concatenate.
 *
 * @param start   The initial index to invoke `extract` for
 * @param n       The number of successive elements to extract starting at
 *                `start`; note: n > 0 only
 * @param extract Callback to invoke for each valid index
 *
 * @return An expression corresponding to the concatenation (in order, from
 *         `start` to `start+n-1`) of the `extract` results and its size
 */
template <typename Extract>
static expr2tc concat_tree(size_t start, size_t n, const Extract &extract)
{
  assert(n);
  if (n == 1)
    return extract(start);

  /* here, n > 1: recursively build 2 sub-expressions to concatenate, both of
   * similar depth logarithmic in n to avoid a stack overflow in convert_ast()
   * down the line when n is large, for instance in #732 case 2.
   *
   * We could also return the size along with the expression in order to
   * avoid unnecessarily re-computing it in this recursion by calling
   * type_byte_size_bits() on the exprs for both branches: both results are
   * already known and available. When `extract` operates on an array, its
   * subtype's size indeed only would need to be computed once, regardless of
   * `n`. However, I've not been able to measure performance benefits as the
   * dynamic allocations `extract` usually performs dwarf the size computation.
   */
  expr2tc a = concat_tree(start, n / 2, extract);
  expr2tc b = concat_tree(start + (n / 2), n - (n / 2), extract);
  size_t sz = type_byte_size_bits(a->type).to_uint64() +
              type_byte_size_bits(b->type).to_uint64();
  return concat2tc(get_uint_type(sz), a, b);
}

bool lowest_address_high()
{
  return config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN;
}

unsigned flattened_position(unsigned offset, unsigned width, unsigned total)
{
  assert(offset + width <= total);
  return lowest_address_high() ? total - offset - width : offset;
}

expr2tc union_member_bits(const expr2tc &bits, unsigned width)
{
  const unsigned total = bits->type->get_width();
  if (!lowest_address_high() || !width)
    return typecast2tc(get_uint_type(width), bits);
  return extract2tc(get_uint_type(width), bits, total - 1, total - width);
}

expr2tc union_bits_with_member(
  const expr2tc &rest,
  const expr2tc &member,
  unsigned bits)
{
  const unsigned width = member->type->get_width();
  if (!width || width >= bits)
    return member;
  const type2tc rest_type = get_uint_type(bits - width);
  if (lowest_address_high())
    return concat2tc(
      get_uint_type(bits),
      member,
      extract2tc(rest_type, rest, bits - width - 1, 0));
  return concat2tc(
    get_uint_type(bits), extract2tc(rest_type, rest, bits - 1, width), member);
}

expr2tc union_with_member_bits(const with2t &with)
{
  const type2tc &member =
    to_union_type(with.type)
      .members[struct_union_get_component_number(
                 with.type, to_constant_string2t(with.update_field).value)
                 .value()];
  const unsigned w = type_byte_size_bits(member).to_uint64();
  if (!w)
    return expr2tc();
  return bitcast2tc(get_uint_type(w), typecast2tc(member, with.update_value));
}

expr2tc union_bits_of_member(const expr2tc &member, unsigned bits)
{
  if (!lowest_address_high())
    return member;
  return union_bits_with_member(gen_zero(get_uint_type(bits)), member, bits);
}

static size_t flattened_index(size_t i, size_t n)
{
  return lowest_address_high() ? i : n - i - 1;
}

static expr2tc flatten_to_bitvector(const expr2tc &new_expr)
{
  // Easy cases, no need to concat anything

  /* keep this condition in sync with concat2t's assumptions */
  if (is_unsignedbv_type(new_expr))
    return new_expr;

  if (is_number_type(new_expr) || is_pointer_type(new_expr))
    return bitcast2tc(get_uint_type(new_expr->type->get_width()), new_expr);

  // Wholly zero-width aggregates (unions/structs of empty types) have no
  // bits to flatten. Return a width-0 sentinel; downstream simplification
  // and slicing drop it before it reaches the SMT backend.
  if (new_expr->type->get_width() == 0)
    return constant_int2tc(get_uint_type(0), BigInt(0));

  // If it is an array or a vector, concat every element into a big bitvector
  if (is_array_type(new_expr) || is_vector_type(new_expr))
  {
    // Assume only fixed-size arrays
    const expr2tc &size = array_or_vector_size(new_expr->type);
    assert(
      !array_or_vector_size_is_infinite(new_expr->type) && !is_nil_expr(size) &&
      is_constant_int2t(size) && "Can't flatten array with unbounded size");

    // Iterate over each element and flatten them
    const constant_int2t &intref = to_constant_int2t(size);
    assert(intref.value > 0);

    size_t sz = intref.value.to_uint64();
    type2tc idx = index_type2();
    const type2tc &subtype = array_or_vector_subtype(new_expr->type);

    auto extract = [&](size_t i) {
      /* The sub-expression should be flattened as well */
      return flatten_to_bitvector(index2tc(
        subtype, new_expr, constant_int2tc(idx, flattened_index(i, sz))));
    };

    return concat_tree(0, sz, extract);
  }

  // If it is a struct, concat all members into a big bitvector
  // TODO: this is similar to concat array elements, should we merge them?
  if (has_struct_layout(new_expr))
  {
    const type2tc layout = struct_layout(new_expr->type);
    const struct_type2t &structtype = to_struct_type(layout);

    // Zero-width members (e.g. empty C++ class fields) contribute no bits
    // and must be excluded: SMT backends reject width-0 bit-vector sorts
    // when they appear as concat operands. The wholly zero-width case is
    // already handled by the top-level get_width() == 0 guard above.
    std::vector<size_t> nonempty;
    nonempty.reserve(structtype.members.size());
    for (size_t i = 0; i < structtype.members.size(); i++)
      if (type_byte_size_bits(structtype.members[i]) > 0)
        nonempty.push_back(i);

    auto extract = [&](size_t i) {
      size_t idx = nonempty[flattened_index(i, nonempty.size())];
      return flatten_to_bitvector(member2tc(
        structtype.members[idx], new_expr, structtype.member_names[idx]));
    };

    return concat_tree(0, nonempty.size(), extract);
  }

  if (is_union_type(new_expr))
  {
    size_t sz = type_byte_size_bits(new_expr->type).to_uint64();
    return extract2tc(get_uint_type(sz), new_expr, sz - 1, 0);
  }

  log_error(
    "Unrecognized type {} when flattening to bytes",
    get_type_id(*new_expr->type));
  abort();
}

/* A pointer is an (object, offset) tuple, and its machine representation is its
 * numeric address. That address does not identify it: finalize_pointer_chain()
 * deliberately lets object 1, INVALID, overlap every other object, so
 * convert_typecast_to_ptr() cannot tell which pointer an address came from and
 * a pointer flattened into an untyped byte object read back as a different one
 * (#7855).
 *
 * The address has to stay the representation -- a program can memset pointer
 * storage or store a literal into it, and reading that back must still mean
 * what the bits say (regression/esbmc/memset_pointer). So keep it and record
 * every pointer a bitcast flattens.
 *
 * Flattened pointers sharing an address are tied: two values with the same
 * object representation compare equal (C17 6.2.6.1p4). Exempt are two that
 * each point into a heap object: live ones lie apart already, and an allocation
 * may reuse the address of a freed one (#13402). A rebuilt pointer is
 * not tied but defined: it is the flattened pointer its bits came from, or the
 * address-space reconstruction when none matches. Tying the reconstruction
 * instead pins it to the live object at that address and makes a NULL-based
 * pointer unsatisfiable (#7965).
 *
 * Only bitcast takes this path. A typecast keeps plain C integer-to-pointer
 * semantics, where the address really is all the program has. */

bool smt_solver_baset::pointer_repr_applies(
  const type2tc &ptr_type,
  const type2tc &bv_type)
{
  /* A CHERI pointer carries a third, capability field this pair would drop. */
  if (config.ansi_c.cheri)
    return false;

  /* A narrower or wider reinterpretation truncates or extends the stored bits,
   * so the value read back is not the representation that went in. */
  return ptr_type->get_width() == bv_type->get_width();
}

/** @p ptr with the member, index and typecast nodes the simplifier folds
 *  removed, looking through same-type typecasts of their operand, as the
 *  pointer appears in the SSA step that holds it. */
static expr2tc folded_pointer(expr2tc ptr)
{
  while (is_member2t(ptr) || is_index2t(ptr) || is_typecast2t(ptr))
  {
    expr2tc &source = is_member2t(ptr)  ? to_member2t(ptr).source_value
                      : is_index2t(ptr) ? to_index2t(ptr).source_value
                                        : to_typecast2t(ptr).from;
    if (
      is_typecast2t(source) && to_typecast2t(source).from->type == source->type)
      source = to_typecast2t(source).from;
    expr2tc folded = ptr->do_simplify();
    if (is_nil_expr(folded) || folded == ptr)
      break;
    ptr = folded;
  }
  return ptr;
}

smt_astt smt_solver_baset::encode_pointer_repr(
  const expr2tc &ptr,
  const type2tc &to_type)
{
  /* The pointer a byte update overwrites: once a byte changes, its bits name
   * no pointer, and recording each partial value swamps the solver. Bits an
   * earlier byte update stored are its representation (C17 6.2.6.1p4);
   * rebuilding a pointer from them and taking its address again nests one
   * address-space search per byte copied (#9227). */
  if (ptr == step_overwritten)
    if (
      auto it = stored_pointer_bits.find(ptr); it != stored_pointer_bits.end())
      return it->second.first;
  smt_astt address = convert_ast(typecast2tc(to_type, ptr));
  /* A flattened pointer's bytes read back as its address only within the
   * bit-vector range, which an Int address is not held to. */
  if (int_encoding)
    pointer_address_bytes_of(ptr, to_type->get_width());
  if (ptr == step_overwritten)
    return address;
  smt_astt pointer = convert_ast(ptr);
  smt_astt in_heap = points_into_heap(ptr);
  flattened.emplace(
    bitcast2tc(to_type, ptr),
    ptr_flatten_entry{address, pointer, nullptr, in_heap, ctx_level, 0});
  const size_t id = record_flattened_pointer(address, pointer, in_heap);
  // A symbol reaches a later step through ptr_flow instead.
  if (expr2tc value = folded_pointer(ptr); !is_symbol2t(value))
    flattened_values[value].emplace_back(ctx_level, id);
  return address;
}

smt_astt smt_solver_baset::points_into_heap(const expr2tc &ptr)
{
  const type2tc type = ptraddr_type2();
  const expr2tc object = pointer_object2tc(type, ptr);
  const expr2tc address = typecast2tc(type, ptr);
  auto bound = [&type](const char *which, unsigned id) {
    return symbol2tc(type, fmt::format("__ESBMC_ptr_obj_{}_{}", which, id));
  };
  smt_astt inside = mk_smt_bool(false);
  for (const auto &[id, may_be_freed] : addr_space_data.back())
    if (may_be_freed)
      inside = mk_or(
        inside,
        convert_ast(and2tc(
          equality2tc(object, constant_int2tc(type, BigInt(id))),
          and2tc(
            lessthanequal2tc(bound("start", id), address),
            lessthanequal2tc(address, bound("end", id))))));
  return inside;
}

size_t smt_solver_baset::record_flattened_pointer(
  smt_astt address,
  smt_astt pointer,
  smt_astt in_heap)
{
  smt_astt guard = step_guard ? step_guard : mk_smt_bool(true);
  /* The ties of an equal entry are asserted already. It moves to the back,
   * where decode_pointer_repr() looks for the latest flattens. */
  const auto same = std::find_if(
    ptr_flatten_history.begin(),
    ptr_flatten_history.end(),
    [&](const ptr_flatten_entry &e) {
      return e.address == address && e.pointer == pointer && e.guard == guard &&
             e.in_heap == in_heap;
    });
  if (same != ptr_flatten_history.end())
  {
    std::rotate(same, std::next(same), ptr_flatten_history.end());
    const size_t id = ptr_flatten_history.back().id;
    step_flattens.insert(id);
    return id;
  }

  const ptr_flatten_entry flat{
    address, pointer, guard, in_heap, ctx_level, flatten_count++};
  step_flattens.insert(flat.id);

  for (const ptr_flatten_entry &prev : ptr_flatten_history)
  {
    smt_astt tied = pointer->eq(this, prev.pointer);
    if (address_reusable)
      tied = mk_or(tied, mk_and(flat.in_heap, prev.in_heap));
    assert_ast(mk_implies(
      mk_and(mk_and(flat.guard, prev.guard), mk_eq(address, prev.address)),
      tied));
  }

  ptr_flatten_history.push_back(flat);
  return flat.id;
}

void smt_solver_baset::begin_step(const expr2tc &guard, const expr2tc &cond)
{
  step_sources.clear();
  step_flattens.clear();

  /* A bitcast converted in an earlier step is a cache hit here, so
   * encode_pointer_repr() does not run; it is re-recorded under this step's
   * guard below. A pointer flattened inside such an aggregate shows up only by
   * its value, which makes its flattens sources here. The walk is memoised:
   * SSA steps are DAGs (#7474). */
  std::vector<ptr_flatten_entry> reused;
  if (!ptr_flow.empty() || !flattened.empty())
  {
    std::unordered_set<const expr2t *> seen;
    std::function<void(const expr2tc &)> walk = [&](const expr2tc &e) {
      if (!e || !seen.insert(e.get()).second)
        return;
      if (is_symbol2t(e))
      {
        auto it = ptr_flow.find(to_symbol2t(e).get_symbol_name());
        if (it != ptr_flow.end())
          step_sources.insert(
            it->second.second.begin(), it->second.second.end());
      }
      else if (auto it = flattened.find(e); it != flattened.end())
        reused.push_back(it->second);
      // The bitcast a union WITH flattens is made in conversion, not held.
      else if (is_with2t(e) && is_union_type(e))
      {
        const expr2tc bits = union_with_member_bits(to_with2t(e));
        if (
          auto f = bits ? flattened.find(bits) : flattened.end();
          f != flattened.end())
          reused.push_back(f->second);
      }
      else if (auto v = flattened_values.find(e); v != flattened_values.end())
        for (const auto &flatten : v->second)
          step_sources.insert(flatten.second);
      e->foreach_operand(walk);
    };
    walk(guard);
    walk(cond);
  }

  step_guard = convert_ast(guard);
  for (const ptr_flatten_entry &flat : reused)
    record_flattened_pointer(flat.address, flat.pointer, flat.in_heap);
}

/** Whether @p alloc, a value of __ESBMC_alloc, only adds allocations to an
 *  earlier version. */
static bool only_allocates(const expr2tc &alloc)
{
  if (is_symbol2t(alloc))
    return to_symbol2t(alloc).thename == "c:@__ESBMC_alloc";
  if (is_with2t(alloc))
    return is_true(to_with2t(alloc).update_value) &&
           only_allocates(to_with2t(alloc).source_value);
  if (is_if2t(alloc))
    return only_allocates(to_if2t(alloc).true_value) &&
           only_allocates(to_if2t(alloc).false_value);
  return is_constant_array_of2t(alloc);
}

void smt_solver_baset::note_assignment(const expr2tc &lhs, const expr2tc &rhs)
{
  if (to_symbol2t(lhs).thename == "c:@__ESBMC_alloc" && !only_allocates(rhs))
    heap_freed = true;
  step_assigned = to_symbol2t(lhs).get_symbol_name();
  note_heap_validity(lhs, rhs);
  // A byte store into a pointer held in an array or struct is a WITH around
  // the byte update.
  expr2tc stored = rhs;
  expr2tc at = lhs;
  while (is_with2t(stored))
  {
    const with2t &with = to_with2t(stored);
    at = is_array_or_vector_type(with.type)
           ? expr2tc(index2tc(
               array_or_vector_subtype(with.type), at, with.update_field))
           : expr2tc(member2tc(
               with.update_value->type,
               at,
               to_constant_string2t(with.update_field).value));
    stored = with.update_value;
  }
  const bool pointer_store =
    is_pointer_type(stored) && is_byte_update2t(stored);
  step_overwritten =
    pointer_store ? to_byte_update2t(stored).source_value : expr2tc();
  step_stored = pointer_store ? stored : expr2tc();
  step_stored_at = pointer_store ? at : expr2tc();
}

void smt_solver_baset::end_step()
{
  step_sources.insert(step_flattens.begin(), step_flattens.end());
  if (!step_assigned.empty() && !step_sources.empty())
    ptr_flow.try_emplace(step_assigned, ctx_level, step_sources);
  step_guard = nullptr;
  step_sources.clear();
  step_flattens.clear();
  step_assigned.clear();
  step_overwritten = expr2tc();
  step_stored = expr2tc();
  step_stored_at = expr2tc();
}

/** The pointer whose flattened representation is bits [lo, lo + width) of
 *  @p e whenever @p untouched holds (nil: always), looking through extracts,
 *  truncations, byte updates that leave those bits alone, union withs and the
 *  struct and array layout of flatten_to_bitvector. The pointer is nil when
 *  that is not evident. */
struct flattened_pointert
{
  expr2tc pointer;
  expr2tc untouched;
};

static flattened_pointert
pointer_flattened_at(const expr2tc &e, unsigned lo, unsigned width);

static flattened_pointert
flattened_past_byte_update(const byte_update2t &bu, unsigned lo, unsigned width)
{
  if (bu.update_value->type->get_width() != 8)
    return {};

  const unsigned src_width = bu.source_value->type->get_width();
  if (is_constant_int2t(bu.source_offset))
  {
    // The byte convert_byte_update_bv_mode() writes; it skips out-of-range
    // ones.
    const BigInt offset = to_constant_int2t(bu.source_offset).value;
    if (offset < 0 || offset >= src_width / 8)
      return {};
    const BigInt byte = bu.big_endian ? (src_width / 8) - 1 - offset : offset;
    if (byte * 8 >= lo + width || byte * 8 + 8 <= lo)
      return pointer_flattened_at(bu.source_value, lo, width);
    return {};
  }

  flattened_pointert inner = pointer_flattened_at(bu.source_value, lo, width);
  if (!inner.pointer || inner.untouched)
    return {};
  // The byte convert_byte_update_bv_mode() clears, against these bits.
  const type2tc t = get_uint_type(src_width);
  expr2tc mask =
    shl2tc(t, constant_int2tc(t, BigInt(255)), byte_update_bit_offset(bu));
  BigInt bits = (BigInt::power2(width) - 1) * BigInt::power2(lo);
  return {
    inner.pointer,
    equality2tc(bitand2tc(t, mask, constant_int2tc(t, bits)), gen_zero(t))};
}

static flattened_pointert
flattened_in_value(const expr2tc &v, unsigned lo, unsigned width);

static flattened_pointert
flattened_in_struct(const expr2tc &from, unsigned lo, unsigned width)
{
  const struct_type2t &st = to_struct_type(from->type);
  const unsigned total = from->type->get_width();
  flattened_pointert found;
  unsigned member_offset = 0;
  for (size_t i = 0; i < st.members.size(); ++i)
  {
    const unsigned w = type_byte_size_bits(st.members[i]).to_uint64();
    member_offset += w;
    if (!w)
      continue;
    const unsigned member_lo = flattened_position(member_offset - w, w, total);
    if (member_lo <= lo && lo + width <= member_lo + w)
      found = flattened_in_value(
        member2tc(st.members[i], from, st.member_names[i]),
        lo - member_lo,
        width);
  }
  // The walk assumes no padding outside the members, as flatten_to_bitvector.
  return member_offset == total ? found : flattened_pointert{};
}

/* The bits of a union just written through one member, laid out as
 * union_bits_with_member() lays them out. */
static flattened_pointert
flattened_in_union_with(const with2t &with, unsigned lo, unsigned width)
{
  const expr2tc bits = union_with_member_bits(with);
  if (is_nil_expr(bits))
    return {};
  const unsigned w = bits->type->get_width();
  const unsigned member_lo =
    flattened_position(0, w, type_byte_size_bits(with.type).to_uint64());
  if (lo < member_lo || lo + width > member_lo + w)
    return {};
  return pointer_flattened_at(bits, lo - member_lo, width);
}

/* The layout flatten_to_bitvector() gives an array. */
static flattened_pointert
flattened_in_array(const expr2tc &from, unsigned lo, unsigned width)
{
  const type2tc &subtype = to_array_type(from->type).subtype;
  const unsigned w = type_byte_size_bits(subtype).to_uint64();
  const unsigned total = from->type->get_width();
  const unsigned i = flattened_position(lo / w * w, w, total) / w;
  const unsigned elem_lo = flattened_position(i * w, w, total);
  if (lo + width > elem_lo + w)
    return {};
  return flattened_in_value(
    index2tc(subtype, from, constant_int2tc(index_type2(), BigInt(i))),
    lo - elem_lo,
    width);
}

/** As pointer_flattened_at, for bits [lo, lo + width) of @p v's object
 *  representation as flatten_to_bitvector() lays it out. */
static flattened_pointert
flattened_in_value(const expr2tc &v, unsigned lo, unsigned width)
{
  if (is_typecast2t(v) && to_typecast2t(v).from->type == v->type)
    return flattened_in_value(to_typecast2t(v).from, lo, width);

  if (is_pointer_type(v) && lo == 0 && width == v->type->get_width())
    return {v, expr2tc()};

  if (is_struct_type(v))
    return flattened_in_struct(v, lo, width);

  if (
    is_array_type(v) && !array_or_vector_size_is_infinite(v->type) &&
    is_constant_int2t(to_array_type(v->type).array_size))
    return flattened_in_array(v, lo, width);

  if (
    is_with2t(v) && is_union_type(v) &&
    is_constant_string2t(to_with2t(v).update_field))
    return flattened_in_union_with(to_with2t(v), lo, width);

  return {};
}

static flattened_pointert
pointer_flattened_at(const expr2tc &e, unsigned lo, unsigned width)
{
  if (is_extract2t(e))
    return pointer_flattened_at(
      to_extract2t(e).from, lo + to_extract2t(e).lower, width);

  if (is_byte_update2t(e))
    return flattened_past_byte_update(to_byte_update2t(e), lo, width);

  // A truncation, as union_member_bits() reads a member: the low bits stay.
  if (
    is_typecast2t(e) && is_unsignedbv_type(e) &&
    is_unsignedbv_type(to_typecast2t(e).from) &&
    lo + width <= e->type->get_width() &&
    e->type->get_width() <= to_typecast2t(e).from->type->get_width())
    return pointer_flattened_at(to_typecast2t(e).from, lo, width);

  if (!is_bitcast2t(e))
    return {};
  return flattened_in_value(to_bitcast2t(e).from, lo, width);
}

smt_astt smt_solver_baset::decode_pointer_repr(
  const expr2tc &repr,
  const type2tc &to_type)
{
  /* Bits that are one pointer's representation, untouched since it was
   * flattened, read back as that pointer. A byte-wise copy of a struct that
   * holds pointers otherwise rebuilds each of them from every flatten reaching
   * it, once per byte copied. */
  const flattened_pointert same =
    pointer_flattened_at(repr, 0, repr->type->get_width());
  smt_astt original = nullptr;
  if (same.pointer)
  {
    original = convert_ast(
      same.pointer->type == to_type ? same.pointer
                                    : typecast2tc(to_type, same.pointer));
    if (!same.untouched)
      return original;
  }

  smt_astt address = convert_ast(repr);
  smt_astt pointer = convert_ast(typecast2tc(to_type, repr));
  /* begin_step() re-records a flatten under every later step that reuses it,
   * so one pointer at one address reaches a rebuild as many sources; they get
   * one ite, under any of their guards. Only the latest max_rebuild_sources
   * pointers are kept: each adds an ite over pointer tuples, and data flow can
   * hand one rebuild hundreds, which ran the C++ stream and map suites out of
   * memory. An address only a dropped source holds gets the address-space
   * reconstruction, as before #7895. */
  struct source_groupt
  {
    const ptr_flatten_entry *flat;
    ast_vec guards;
  };
  std::vector<source_groupt> groups;
  std::map<std::pair<smt_astt, smt_astt>, size_t> group_of;
  for (auto it = ptr_flatten_history.rbegin(); it != ptr_flatten_history.rend();
       ++it)
  {
    if (!step_sources.contains(it->id))
      continue;
    const std::pair key{it->address, it->pointer};
    auto found = group_of.find(key);
    if (found == group_of.end())
    {
      if (groups.size() == max_rebuild_sources)
        continue;
      found = group_of.emplace(key, groups.size()).first;
      groups.push_back({&*it, {}});
    }
    groups[found->second].guards.push_back(it->guard);
  }
  for (auto g = groups.rbegin(); g != groups.rend(); ++g)
    pointer = g->flat->pointer->ite(
      this,
      mk_and(make_n_ary_or(g->guards), mk_eq(address, g->flat->address)),
      pointer);
  if (same.pointer)
    pointer = original->ite(this, convert_ast(same.untouched), pointer);
  return pointer;
}

/** The pointer leg of convert_bitcast. Null when neither side is a pointer
 *  whose representation this pair can carry. */
smt_astt smt_solver_baset::convert_pointer_bitcast(
  const expr2tc &from,
  const type2tc &to_type)
{
  if (
    is_pointer_type(from->type) && is_bv_type(to_type) &&
    pointer_repr_applies(from->type, to_type))
    return encode_pointer_repr(from, to_type);

  if (
    is_pointer_type(to_type) && is_bv_type(from->type) &&
    pointer_repr_applies(to_type, from->type))
    return decode_pointer_repr(from, to_type);

  if (
    is_pointer_type(to_type) &&
    (has_struct_layout(from) || is_array_type(from)))
    return convert_ast(bitcast2tc(to_type, flatten_to_bitvector(from)));

  // The inverse of reading a pointer's bits in convert_bitcast_to_fp.
  if (is_pointer_type(to_type) && is_fractional_type(from->type))
    return convert_ast(bitcast2tc(
      to_type, bitcast2tc(get_uint_type(from->type->get_width()), from)));

  return nullptr;
}

/** Read a floating-point value from the bits of @p from. Null when those bits
 *  are not in a form this can take apart. */
smt_astt smt_solver_baset::convert_bitcast_to_fp(
  const expr2tc &from,
  const type2tc &to_type)
{
  expr2tc new_from = from;

  // Converting from struct/array to fp, we simply convert it to bv and use
  // the bv to fp method to do the job for us
  if (is_struct_type(new_from) || is_array_type(new_from) || is_pointer_type(new_from))
    new_from = flatten_to_bitvector(new_from);

  // A pointer's bits read as a double, e.g. a list cell holding an object
  // reference compared as a float (#4780).
  if (is_pointer_type(new_from))
    new_from = bitcast2tc(get_uint_type(new_from->type->get_width()), new_from);

  // When int_encoding is true, integer types are represented as integers
  // in the SMT solver, but fp_api expects bitvectors. Fall back to value-based
  // conversion.
  if (
    int_encoding &&
    (is_signedbv_type(new_from) || is_unsignedbv_type(new_from)))
  {
    return int_mode_fp_from_bits(new_from, to_floatbv_type(to_type));
  }

  // from bitvectors should go through the fp api
  if (is_bv_type(new_from) || is_union_type(new_from))
  {
    smt_astt bits = convert_ast(new_from);
    smt_astt fp = fp_api->mk_from_bv_to_fp(bits, convert_sort(to_type));
    fp_bits.insert({fp, {bits, ctx_level}});
    return fp;
  }

  return nullptr;
}

/** The bits of the float @p from: those it was built from when it came from
 *  a bitcast of a bit-vector, see fp_bits. */
smt_astt smt_solver_baset::convert_fp_to_bits(const expr2tc &from)
{
  smt_astt fp = convert_ast(from);
  auto it = fp_bits.find(fp);
  if (it != fp_bits.end())
    return it->second.first;
  return fp_api->mk_from_fp_to_bv(fp);
}

/** Rebuild a struct from the bits of @p from, member by member. Null when
 *  those bits are not in a form this can take apart. */
smt_astt smt_solver_baset::convert_bitcast_to_struct(
  const expr2tc &from,
  const type2tc &to_type)
{
  expr2tc new_from = from;

  // Converting from fp or a pointer to struct, we simply convert it to bv and
  // use the bv to struct method to do the job for us
  if (is_floatbv_type(new_from) || is_pointer_type(new_from))
    new_from = bitcast2tc(get_uint_type(new_from->type->get_width()), new_from);

  // Converting from an array or another struct, we convert it to bv and use
  // the bv to struct method to do the job for us
  if (is_array_type(new_from) || has_struct_layout(new_from))
    new_from = flatten_to_bitvector(new_from);

  if (!is_bv_type(new_from) && !is_union_type(new_from))
    return nullptr;

  const type2tc layout = struct_layout(to_type);
  const struct_type2t &structtype = to_struct_type(layout);

  // We have to reconstruct the struct from the bitvector, so do it
  // by extracting the offsets+size of each member from the bitvector.
  // Zero-width members (e.g. empty C++ class fields) occupy no bits:
  // emit a zero-valued constant of that type instead of a width-0 extract.
  std::vector<expr2tc> fields;
  for (unsigned int i = 0; i < structtype.members.size(); i++)
  {
    const type2tc &member_type = structtype.members[i];
    unsigned int sz = type_byte_size_bits(member_type).to_uint64();
    if (sz == 0)
    {
      fields.push_back(gen_zero(member_type));
      continue;
    }
    unsigned int offset = flattened_position(
      member_offset_bits(to_type, structtype.member_names[i]).to_uint64(),
      sz,
      new_from->type->get_width());
    expr2tc tmp =
      extract2tc(get_uint_type(sz), new_from, offset + sz - 1, offset);
    fields.push_back(bitcast2tc(member_type, tmp));
  }

  return convert_ast(constant_struct2tc(to_type, fields));
}

/* A cast involving a vector reinterprets the object representation, so it has
 * to follow the target's byte order: on a big-endian target
 * flatten_to_bitvector puts the lowest-addressed byte highest. This puts it
 * lowest, and back, byte swapping being its own inverse (#7905). */
static expr2tc in_memory_order(const expr2tc &bits)
{
  return lowest_address_high() ? bswap2tc(bits->type, bits) : bits;
}

static expr2tc to_memory_order(const expr2tc &value)
{
  return in_memory_order(flatten_to_bitvector(value));
}

static expr2tc from_memory_order(const expr2tc &bits, const type2tc &type)
{
  return bitcast2tc(type, in_memory_order(bits));
}

/** The object representation of @p value, lowest address in the low bits. */
static expr2tc object_bits(const expr2tc &value)
{
  if (!is_vector_type(value))
    return to_memory_order(value);

  const vector_type2t &vec = to_vector_type(value->type);
  const size_t lanes = to_constant_int2t(vec.array_size).value.to_uint64();
  return concat_tree(0, lanes, [&](size_t i) {
    return to_memory_order(index2tc(
      vec.subtype, value, constant_int2tc(index_type2(), lanes - i - 1)));
  });
}

/** Read an object of @p type back from its representation @p bits. */
static expr2tc from_object_bits(const expr2tc &bits, const type2tc &type)
{
  if (!is_vector_type(type))
    return from_memory_order(bits, type);

  const vector_type2t &vec = to_vector_type(type);
  const size_t lanes = to_constant_int2t(vec.array_size).value.to_uint64();
  const size_t lane_bits = type_byte_size_bits(vec.subtype).to_uint64();
  std::vector<expr2tc> members;
  members.reserve(lanes);
  for (size_t i = 0; i < lanes; i++)
    members.push_back(from_memory_order(
      extract2tc(
        get_uint_type(lane_bits),
        bits,
        ((i + 1) * lane_bits) - 1,
        i * lane_bits),
      vec.subtype));
  return constant_vector2tc(type, members);
}

/* Under integer encoding there are no bits to lay out, so cast lane by lane,
 * converting the value as a scalar bitcast there does. Lanes of another width
 * have no such reading. */
static expr2tc lanewise_bitcast(const expr2tc &from, const type2tc &to)
{
  const bool same_lanes =
    is_vector_type(from) && is_vector_type(to) &&
    to_constant_int2t(to_vector_type(from->type).array_size).value ==
      to_constant_int2t(to_vector_type(to).array_size).value;
  if (!same_lanes)
  {
    log_error("Cannot bitcast a vector to another lane width under --ir");
    abort();
  }

  const vector_type2t &vec = to_vector_type(to);
  const size_t lane_count = to_constant_int2t(vec.array_size).value.to_uint64();
  std::vector<expr2tc> lanes;
  lanes.reserve(lane_count);
  for (size_t i = 0; i < lane_count; i++)
    lanes.push_back(bitcast2tc(
      vec.subtype,
      index2tc(
        to_vector_type(from->type).subtype,
        from,
        constant_int2tc(index_type2(), i))));
  return constant_vector2tc(to, lanes);
}

static bool is_vector_bitcast(const type2tc &from, const type2tc &to)
{
  return (is_vector_type(from) || is_vector_type(to)) &&
         !is_structure_type(from) && !is_structure_type(to);
}

/** The bits of the real-encoded float @p from, as an unsigned integer. A
 *  real carries no bit pattern, so only a constant's bits are known; any
 *  other float gets unconstrained bits, the same for every read of it. */
smt_astt smt_solver_baset::int_mode_fresh_fp_bits(
  smt_astt fp,
  smt_astt nan,
  const floatbv_type2t &type)
{
  const unsigned width = type.get_width();
  smt_astt zero = mk_smt_int(BigInt(0));
  smt_astt bits = mk_fresh(mk_int_sort(), "int_mode_fp_bits::", nullptr);
  assert_ast(mk_le(zero, bits));
  assert_ast(mk_lt(bits, mk_smt_int(BigInt::power2(width))));

  // Unless the float is a NaN, its sign and whether it is zero still show in
  // the bits: the sign bit, and a zero magnitude (#2579). Under --ir a
  // nondet float may be a NaN without a predicate, so only --ir-ieee can tell
  // that the bits are no NaN pattern.
  smt_astt sign_bit = mk_smt_int(BigInt::power2(width - 1));
  smt_astt negative = ir_ieee_api->is_negative(fp);
  smt_astt sign_set = mk_le(sign_bit, bits);
  smt_astt is_zero = mk_eq(fp, get_zero_real());
  smt_astt zero_magnitude = mk_eq(mk_mod(bits, sign_bit), zero);
  smt_astt facts = mk_and(
    mk_and(mk_implies(negative, sign_set), mk_implies(sign_set, negative)),
    mk_and(
      mk_implies(is_zero, zero_magnitude),
      mk_implies(zero_magnitude, is_zero)));
  smt_astt nan_bits = int_mode_bits_are_nan(bits, type);
  if (ir_ieee)
    facts = mk_and(facts, mk_not(nan_bits));
  if (nan)
    facts = mk_ite(nan, nan_bits, facts);
  assert_ast(facts);
  return bits;
}

smt_astt smt_solver_baset::int_mode_fp_bits(const expr2tc &from)
{
  smt_astt carried = convert_ast(from);
  smt_astt fp = ir_ieee_api->payload(carried);
  const unsigned width = from->type->get_width();
  if (
    auto it = int_mode_fp_bits_of.find({fp, width});
    it != int_mode_fp_bits_of.end())
    return it->second.first;

  smt_astt nan = ir_ieee_api->get_nan_pred(carried);
  smt_astt bits =
    is_constant_floatbv2t(from)
      ? mk_smt_int(to_constant_floatbv2t(from).value.pack())
      : int_mode_fresh_fp_bits(fp, nan, to_floatbv_type(from->type));

  // The same bits are the same float, a NaN of either sign aside.
  for (const auto &[key, entry] : int_mode_fp_bits_of)
  {
    if (key.second != width)
      continue;
    smt_astt other_nan = ir_ieee_api->get_nan_pred(key.first);
    smt_astt both_nan =
      nan && other_nan ? mk_and(nan, other_nan) : mk_smt_bool(false);
    assert_ast(mk_implies(
      mk_eq(bits, entry.first), mk_or(mk_eq(fp, key.first), both_nan)));
  }

  int_mode_fp_bits_of.insert({{fp, width}, {bits, ctx_level}});
  return bits;
}

smt_astt smt_solver_baset::int_mode_bits_are_nan(
  smt_astt bits,
  const floatbv_type2t &type)
{
  const unsigned width = type.get_width();
  smt_astt magnitude = mk_mod(bits, mk_smt_int(BigInt::power2(width - 1)));
  BigInt inf_bits =
    (BigInt::power2(type.exponent) - 1) * BigInt::power2(type.fraction);
  return mk_lt(mk_smt_int(inf_bits), magnitude);
}

/** The float whose bits are the integer @p bits under --ir. A float whose
 *  bits were taken earlier is that float when its bits are equal; any other
 *  bits give an unconstrained float with their sign, zero and NaN status. */
smt_astt smt_solver_baset::int_mode_fp_from_bits(
  expr2tc from,
  const floatbv_type2t &type)
{
  const unsigned width = type.get_width();
  if (expr2tc simplified = from->simplify(); !is_nil_expr(simplified))
    from = simplified;
  if (is_constant_int2t(from))
  {
    ieee_floatt value(type);
    BigInt pattern = to_constant_int2t(from).value;
    if (pattern.is_negative())
      pattern += BigInt::power2(width);
    value.unpack(pattern);
    return convert_ast(constant_floatbv2tc(value));
  }
  smt_astt bits = convert_ast(from);
  smt_astt modulus = mk_smt_int(BigInt::power2(width));
  bits = mk_mod(bits, modulus);

  smt_astt fresh = mk_fresh(mk_real_sort(), "int_mode_fp_from_bits::", nullptr);
  smt_astt sign_bit = mk_smt_int(BigInt::power2(width - 1));
  smt_astt nan = int_mode_bits_are_nan(bits, type);
  smt_astt sign_set = mk_le(sign_bit, bits);
  smt_astt is_zero = mk_eq(fresh, get_zero_real());
  ir_ieee_api->store_nan_pred(fresh, nan);
  ir_ieee_api->store_neg_zero_pred(fresh, mk_and(is_zero, sign_set));

  smt_astt value = fresh;
  for (const auto &[key, entry] : int_mode_fp_bits_of)
  {
    if (key.second != width)
      continue;
    smt_astt same = mk_eq(bits, entry.first);
    smt_astt chosen = mk_ite(same, key.first, value);
    ir_ieee_api->merge_preds(chosen, same, key.first, value);
    value = chosen;
  }
  for (const auto &c : int_mode_fp_constants)
    if (c.width == width)
      assert_ast(mk_implies(mk_eq(bits, c.bits), mk_eq(value, c.value)));
  int_mode_fp_bits_of.insert({{value, width}, {bits, ctx_level}});
  return value;
}

void smt_solver_baset::int_mode_note_fp_constant(
  smt_astt value,
  const ieee_floatt &c)
{
  // Bounded so a program with many literals pays a fixed cost per float.
  constexpr size_t max_constants = 64;
  if (
    !ir_ieee || int_mode_fp_constants.size() >= max_constants ||
    (c.is_zero() && c.get_sign()))
    return;
  const unsigned width = c.spec.width();
  smt_astt bits = mk_smt_int(c.pack());
  for (const auto &[key, entry] : int_mode_fp_bits_of)
    if (key.second == width)
      assert_ast(mk_implies(mk_eq(entry.first, bits), mk_eq(key.first, value)));
  int_mode_fp_constants.push_back({value, bits, width, ctx_level});
}

/** The --ir leg of convert_bitcast to an integer type. Null when bits need
 *  no reinterpreting in integer mode. */
smt_astt smt_solver_baset::convert_int_mode_bitcast_to_bv(
  const expr2tc &from,
  const type2tc &to_type)
{
  if (!int_encoding)
    return nullptr;

  // Fixed-point values are real-encoded: cast by value.
  if (is_fixedbv_type(from))
    return convert_ast(typecast2tc(to_type, from));

  const unsigned width = to_type->get_width();
  const bool is_float = is_floatbv_type(from);
  if (
    !is_float && (!is_bv_type(from) || from->type->get_width() != width ||
                  is_signedbv_type(from) == is_signedbv_type(to_type)))
    return nullptr;

  // A typecast would keep the value; a bitcast reads the low bits, which
  // SMT-LIB's Euclidean mod gives as an unsigned value.
  smt_astt modulus = mk_smt_int(BigInt::power2(width));
  smt_astt low_bits =
    mk_mod(is_float ? int_mode_fp_bits(from) : convert_ast(from), modulus);
  if (!is_signedbv_type(to_type))
    return low_bits;
  return mk_ite(
    mk_ge(low_bits, mk_smt_int(BigInt::power2(width - 1))),
    mk_sub(low_bits, modulus),
    low_bits);
}

smt_astt smt_solver_baset::convert_bitcast(const expr2tc &expr)
{
  assert(is_bitcast2t(expr));

  const expr2tc &from = to_bitcast2t(expr).from;
  const type2tc &to_type = to_bitcast2t(expr).type;

  if (smt_astt pointer = convert_pointer_bitcast(from, to_type))
    return pointer;

  if (is_vector_bitcast(from->type, to_type))
    return convert_ast(
      int_encoding ? lanewise_bitcast(from, to_type)
                   : from_object_bits(object_bits(from), to_type));

  if (is_floatbv_type(to_type))
  {
    if (smt_astt fp = convert_bitcast_to_fp(from, to_type))
      return fp;
  }
  else if (is_fixedbv_type(to_type))
  {
    if (is_bv_type(from))
    {
      // Under integer encoding, fixedbv values are real-encoded while the
      // source bitvector is an SMT integer. Returning it unchanged would yield
      // an int-sorted term with a fixedbv expr-type, tripping later real-only
      // operations (e.g. round_real_to_int -> mk_lt sort mismatch). Fall back
      // to a value-based typecast, mirroring the value-based fallbacks in the
      // bv- and floatbv-target branches.
      if (int_encoding)
        return convert_ast(typecast2tc(to_type, from));
      return convert_ast(from);
    }
  }
  else if (is_bv_type(to_type))
  {
    if (smt_astt int_mode = convert_int_mode_bitcast_to_bv(from, to_type))
      return int_mode;

    if (is_floatbv_type(from))
      return convert_fp_to_bits(from);

    if (is_fixedbv_type(from))
      return convert_ast(from);

    if (has_struct_layout(from) || is_array_type(from))
      return convert_ast(flatten_to_bitvector(from));

    if (is_union_type(from))
      return convert_ast(from);
  }
  else if (has_struct_layout(to_type))
  {
    if (smt_astt structure = convert_bitcast_to_struct(from, to_type))
      return structure;
  }
  else if (is_union_type(to_type))
  {
    if (is_bv_type(from))
      return convert_ast(from);
  }
  else if (is_array_type(to_type))
  {
    expr2tc new_from = from;

    if (is_floatbv_type(new_from))
      new_from =
        bitcast2tc(get_uint_type(new_from->type->get_width()), new_from);

    // Converting from struct to array, we convert it to bv and use the bv to
    // struct method to do the job for us
    if (has_struct_layout(new_from))
      new_from = flatten_to_bitvector(new_from);

    if (is_bv_type(new_from) || is_union_type(new_from))
    {
      array_type2t arr_type = to_array_type(to_type);
      type2tc subtype = arr_type.subtype;

      unsigned int sz = subtype->get_width();
      // We shouldn't have any bit left behind
      assert(new_from->type->get_width() % sz == 0);
      unsigned int num_el = new_from->type->get_width() / sz;

      std::vector<expr2tc> elems(num_el);
      type2tc uint_subtype = get_uint_type(sz);
      for (unsigned int i = 0; i < num_el; ++i)
      {
        unsigned int offset =
          flattened_position(i * sz, sz, new_from->type->get_width());
        elems[i] = bitcast2tc(
          subtype, extract2tc(uint_subtype, new_from, offset + sz - 1, offset));
      }

      /* In case to_type is a multi-dimensional array type, the constant_array2t
       * expression will get flattened by convert_ast(). */
      return convert_ast(constant_array2tc(to_type, elems));
    }
  }

  // Cast by value is fine
  return convert_ast(typecast2tc(to_type, from));
}
