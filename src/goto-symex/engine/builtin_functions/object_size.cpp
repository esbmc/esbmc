#include <cassert>
#include <functional>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_builtins.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/expr/type_byte_size.h>
#include <irep2/irep2.h>
#include <util/message/message.h>

namespace
{
/// The object an `address_of` names directly, or nil when `ptr` is not one or
/// does not name an object whose type is the whole object's.
type2tc address_of_object_type(const expr2tc &ptr)
{
  if (!is_address_of2t(ptr))
    return type2tc();

  const address_of2t &addrof = to_address_of2t(ptr);
  if (is_index2t(addrof.ptr_obj))
  {
    const index2t &idx = to_index2t(addrof.ptr_obj);
    if (is_symbol2t(idx.source_value) || is_member2t(idx.source_value))
      return idx.source_value->type;
    return type2tc();
  }

  if (is_member2t(addrof.ptr_obj) || is_symbol2t(addrof.ptr_obj))
    return addrof.ptr_obj->type;

  return type2tc();
}

/// The type of the object `ptr` addresses, for type-0 object-size purposes.
///
/// `item` is one object `ptr` may resolve to; `deref` is the dereference
/// expression, consulted for a struct at a constant offset.
type2tc addressed_object_type(
  const expr2tc &ptr,
  const expr2tc &deref,
  const dereference_callbackt::internal_item &item)
{
  if (type2tc named = address_of_object_type(ptr); !is_nil_type(named))
    return named;

  if (
    is_constant_int2t(item.offset) && is_struct_type(item.object->type) &&
    !is_nil_expr(deref) && !is_empty_type(deref->type))
    return deref->type;

  // The size of the whole object is a property of the object, not of the
  // pointer that reaches it: type-0 __builtin_object_size and
  // __CPROVER_OBJECT_SIZE both mean "how big is the thing this addresses".
  // Taking the pointer's subtype instead reported sizeof(*p) -- 1 for the
  // `signed char *` CPROVER's write-set checks cast to, 0 for a `void *`, and
  // 8 for the `struct S *` that walks a `struct S[4]` -- so a stack `int` came
  // back as 1 byte and the check failed where CBMC proves it.
  return item.object->type;
}

/// The size `size_of` gives the object `ptr` addresses, chosen among the
/// objects `items` lists by each one's value-set guard; `fallback` when it
/// addresses none of them. An item `size_of` gives nil leaves its paths to
/// `fallback` too.
template <class SizeOf>
expr2tc select_by_object(
  const std::list<dereference_callbackt::internal_item> &items,
  expr2tc fallback,
  SizeOf size_of)
{
  for (const auto &item : items)
    if (const expr2tc size = size_of(item); !is_nil_expr(size))
      fallback = if2tc(size_type2(), item.guard, size, fallback);
  return fallback;
}

/// The size `size_of` gives the object `ptr` addresses. A pointer that may
/// address several objects takes the size of the one it addresses, not of
/// whichever the value set lists first; an `&x` operand or a single candidate
/// keeps that object's size unguarded.
template <class SizeOf>
expr2tc size_by_object(
  const std::list<dereference_callbackt::internal_item> &items,
  const expr2tc &ptr,
  const expr2tc &fallback,
  SizeOf size_of)
{
  if (items.empty())
    return fallback;
  if (items.size() == 1 || !is_nil_type(address_of_object_type(ptr)))
    return size_of(items.front());
  return select_by_object(items, fallback, size_of);
}
} // namespace

void goto_symext::intrinsic_builtin_object_size(
  const code_function_call2t &func_call,
  reachability_treet &)
{
  assert(
    func_call.operands.size() == 2 && "Wrong __builtin_object_size signature");
  expr2tc ptr = func_call.operands[0];
  expr2tc type_param = func_call.operands[1];

  cur_state->rename(type_param);

  // Work out what the ptr points at. The size reads no memory, so it makes no
  // validity claims about the object (#11421).
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), ptr);
  dereference(deref, dereferencet::INTERNAL, true);

  expr2tc obj_size;
  if (is_constant_int2t(type_param))
  {
    int64_t param_val = to_constant_int2t(type_param).value.to_int64();
    // Outside 0..3 (and ESBMC's internal whole-object mode): 0, as GCC does.
    bool in_range = param_val >= 0 && param_val <= esbmc_object_size_whole;
    obj_size = object_size_of_type(ptr, deref, in_range ? param_val : 0);
  }
  else
  {
    // GCC and clang reject a non-constant type, but the macro this call comes
    // from bypasses clang's check, so a nondet type selects among GCC's modes.
    obj_size = object_size_of_type(ptr, deref, 0);
    for (int t = 1; t <= 3; t++)
      obj_size = if2tc(
        size_type2(),
        equality2tc(type_param, constant_int2tc(type_param->type, BigInt(t))),
        object_size_of_type(ptr, deref, t),
        obj_size);
  }
  do_simplify(obj_size);

  expr2tc ret_ref = func_call.ret;
  if (!is_nil_expr(ret_ref))
  {
    dereference(ret_ref, dereferencet::READ);
    symex_assign(
      code_assign2tc(ret_ref, typecast2tc(ret_ref->type, obj_size)),
      false,
      cur_state->guard);
  }
}

expr2tc goto_symext::object_size_of_type(
  const expr2tc &ptr,
  const expr2tc &deref,
  int type_value)
{
  bool use_zero_for_unknown = (type_value == 2 || type_value == 3);
  bool consider_offset = (type_value == 1 || type_value == 3);

  // Helper lambda for creating fallback size values when the object
  // cannot be determined:
  //   - type 0/1: an SSIZE_MAX-style cap, 2^(word_size-1)-1 (GCC itself
  //     returns (size_t)-1),
  //   - type 2/3: 0.
  // The type parameter encodes whether we want the full size (0/2)
  // or remaining size after pointer offset (1/3).
  auto create_fallback_size = [&](bool use_zero) {
    return use_zero ? constant_int2tc(size_type2(), BigInt(0))
                    : constant_int2tc(
                        size_type2(),
                        BigInt((1ULL << (config.ansi_c.word_size - 1)) - 1));
  };

  // Note: type_byte_size returns the allocated object size, not just the sum
  // of fields. For structs/unions this includes alignment and padding, which
  // matches GCC's __builtin_object_size semantics. The expression form also
  // sizes a VLA or malloc(n), whose byte count is not a constant.
  auto total_size_of = [&](const dereference_callbackt::internal_item &item) {
    expr2tc size =
      type_byte_size_expr(addressed_object_type(ptr, deref, item), &ns);
    cur_state->rename(size);
    return size;
  };

  // Type 0 or 2: the bytes from the pointer to the end of the whole object it
  // points into, taken per object so its size and the offset agree (#8660).
  auto remaining_in_object =
    [&](const dereference_callbackt::internal_item &item) {
      expr2tc total = typecast2tc(
        get_int64_type(), type_byte_size_expr(item.object->type, &ns));
      expr2tc offset = typecast2tc(get_int64_type(), item.offset);
      cur_state->rename(total);
      cur_state->rename(offset);
      return if2tc(
        size_type2(),
        greaterthan2tc(total, offset),
        typecast2tc(size_type2(), sub2tc(get_int64_type(), total, offset)),
        gen_zero(size_type2()));
    };

  const std::function<expr2tc(const dereference_callbackt::internal_item &)>
    size_of = consider_offset || type_value == esbmc_object_size_whole
                ? std::function(total_size_of)
                : std::function(remaining_in_object);

  expr2tc obj_size = size_by_object(
    internal_deref_items,
    ptr,
    create_fallback_size(use_zero_for_unknown),
    size_of);

  // Type 1 or 3: the bytes remaining after the pointer's offset.
  if (!internal_deref_items.empty() && consider_offset)
  {
    expr2tc offset = pointer_offset2tc(get_int64_type(), ptr);
    cur_state->rename(offset);
    const expr2tc total = typecast2tc(get_int64_type(), obj_size);
    obj_size = if2tc(
      size_type2(),
      greaterthan2tc(total, offset),
      typecast2tc(size_type2(), sub2tc(get_int64_type(), total, offset)),
      gen_zero(size_type2()));
  }
  return obj_size;
}

void goto_symext::intrinsic_get_object_size(
  const code_function_call2t &func_call,
  reachability_treet &)
{
  assert(func_call.operands.size() == 1 && "Wrong get_object_size signature");
  expr2tc ptr = func_call.operands[0];

  // Work out what the ptr points at.
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), ptr);
  dereference(deref, dereferencet::INTERNAL);

  // __ESBMC_get_object_size returns the element count of the array object the
  // pointer addresses. If the pointer cannot be resolved to a concrete object,
  // or the resolved object is not an array, that count is undefined: reading
  // internal_deref_items.front() on an empty container is UB (SIGSEGV in
  // release) and to_array_type() on a non-array trips an assertion. The Python
  // set/graph/bytes operational models can route such a pointer here (issues
  // #4782, #4804, #4805, #5658) — e.g. a `bytes` function parameter has no
  // compile-time array bound, so it decays to a plain pointer with nothing for
  // internal_deref_items to resolve. Rather than aborting, model the count as
  // an unconstrained non-negative nondet value: any concrete length the caller
  // could have passed is covered by some assignment, matching how symex
  // already treats other unresolvable-but-legal sizes (e.g. asprintf's
  // unbounded %s, io.cpp). A pointer that may address several arrays gets the
  // count of the one it addresses on each path.
  auto count_of =
    [](const dereference_callbackt::internal_item &item) -> expr2tc {
    if (!is_array_type(item.object->type))
      return expr2tc();
    return typecast2tc(
      size_type2(), to_array_type(item.object->type).array_size);
  };

  // A pointer that may address several objects takes the count of the one it
  // addresses, not of whichever the value set lists first.
  expr2tc obj_size;
  if (
    internal_deref_items.size() == 1 &&
    is_array_type(internal_deref_items.front().object->type))
    obj_size = count_of(internal_deref_items.front());
  else
  {
    log_debug(
      "goto-symex",
      "__ESBMC_get_object_size: pointer does not resolve to one array; "
      "modelling the count of any other object as an unconstrained nondet "
      "value");
    expr2tc unknown = gen_nondet(size_type2());
    replace_nondet(unknown);
    obj_size = select_by_object(internal_deref_items, unknown, count_of);
  }

  expr2tc ret_ref = func_call.ret;
  if (!is_nil_expr(ret_ref))
  {
    dereference(ret_ref, dereferencet::READ);
    symex_assign(
      code_assign2tc(ret_ref, typecast2tc(ret_ref->type, obj_size)),
      false,
      cur_state->guard);
  }
}
