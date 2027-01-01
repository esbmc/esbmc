#include <stdbool.h>
#include <limits.h>
#include <stdlib.h>
#include <stdint.h> // SIZE_MAX
#include <string.h>
#include "python_types.h"

int __python_scalar_eq_obj(
  const PyObject *a,
  const PyObject *b,
  size_t num_type_id,
  size_t bool_type_id,
  size_t float_type_id);
int __python_str_cmp(const char *a, const char *b);

// Allocate a Python object instance. The frontend emits a call to this for
// `ClassName(...)` so class instances get CPython reference semantics (a
// pointer to a non-expiring object) and survive escaping their defining
// function, instead of dangling as expired stack locals. This body is a
// placeholder: symex intercepts the call (the __ESBMC_new_object handler in
// goto_symext::run_intrinsic) and allocates a typed, non-expiring dynamic
// object -- a single value, not an infinite array -- of the class struct
// carried by the call's result pointer type.
void *__ESBMC_new_object()
{
  return 0;
}

// TODO: There is no such a thing as a generic type in python.
static PyType __ESBMC_generic_type;
static PyType __ESBMC_list_type;
/* The type of a set, which the model keeps as a list. */
static PyType __ESBMC_set_type;

// In --ir (integer/real arithmetic) mode, __ESBMC_alloca returns byte-sorted
// storage; storing a float there truncates the real value. To avoid this, we
// copy float values into this global double array (real-sorted, never expires).
#define __ESBMC_FLOAT_BUF_SIZE 4096
static double __ESBMC_float_buf[__ESBMC_FLOAT_BUF_SIZE];
static size_t __ESBMC_float_buf_idx = 0;

// Set once a store changes an element's type, which the frontend's per-list
// element type map does not see; its == fast path holds only while unset.
bool __ESBMC_list_retyped = false;

// The type_id of an int, set by the frontend under --ir only. Not 0 when unset:
// str.split() stores its words with type_id 0.
size_t __ESBMC_int_type_id = SIZE_MAX;

// The type_id of a pointer that is neither a str nor a list (a class instance,
// a dict), set by the frontend. The shallow copies share it like a nested list.
size_t __ESBMC_ptr_type_id = SIZE_MAX;

// The type_id of a float, set by the frontend.
size_t __ESBMC_float_type_id = SIZE_MAX;

static inline bool
__ESBMC_list_elem_is_shared(const PyObject *o, size_t list_type_id)
{
  return o->size == 0 ||
         (list_type_id != 0 &&
          (o->type_id == list_type_id || o->type_id == __ESBMC_ptr_type_id));
}

/* An 8-byte read of an object whose declared type is not known here. A packed
 * struct has alignment 1, so forming this pointer is defined whatever the
 * object's alignment -- a plain `uint64_t *` cast is not (C23 6.3.2.3p7) --
 * and may_alias lets the read see an object of any effective type, which
 * C23 6.5.1p7 otherwise allows only for character types. ESBMC likewise drops
 * its alignment claim on a packed member, and that claim used to fire ahead of
 * the invalid-pointer dereference behind #4780 and hide it. */
struct __attribute__((packed, may_alias)) __ESBMC_unaligned_i64
{
  int64_t v;
};

// Signed, as an int payload is: under integer encoding an int64 object read
// as uint64_t need not equal the same value read elsewhere (#10493).
static inline int64_t __ESBMC_load_i64(const void *p)
{
  return ((const struct __ESBMC_unaligned_i64 *)p)->v;
}

// Optimized value comparison - avoids memcmp loop unrolling for common sizes
static inline bool
__ESBMC_values_equal(const void *a, const void *b, size_t size)
{
  if (a == b)
    return true;
  // Direct comparison for common sizes - no loop needed
  // Python frontend maps: int/float -> 8 bytes, bool -> 1 byte
  if (size == 8)
    return __ESBMC_load_i64(a) == __ESBMC_load_i64(b);
  if (size == 1)
    return *(const unsigned char *)a == *(const unsigned char *)b;
  if (size == 16)
    return __ESBMC_load_i64(a) == __ESBMC_load_i64(b) &&
           __ESBMC_load_i64((const unsigned char *)a + 8) ==
             __ESBMC_load_i64((const unsigned char *)b + 8);
  // Fallback for larger/unusual sizes. A word-wise compare loop here would
  // unwind --unwind times on every symbolic-size comparison, with no benefit
  // to any converging test (large-struct compares only occur in tests that
  // stay KNOWNBUG on the symbolic-list scalability wall, #5121).
  return memcmp(a, b, size) == 0;
}

// CPython's `a is b or a == b`, by which containers compare their members. The
// NaN object a member holds is not recorded, so whether two NaNs are one object
// is left open, by an unset local: test generation takes a nondet call for a
// program input.
bool __ESBMC_float_is_or_eq(double a, double b)
{
  bool one_object;
  return a == b || (a != a && b != b && one_object);
}

// Compares two elements that are tuples whose bytes or type ids do not tell
// whether they are equal: 0.0 equals -0.0, 1 equals 1.0, and a str is held by
// value in one tuple and by pointer in another. 1 if equal, 0 if not, 3 if the
// bytes decide although the type ids differ, and 2 for all other elements. The
// frontend, which knows the members, writes the body, and sets the flag if a
// program has such tuples.
int __ESBMC_tuple_equal(
  const void *a,
  size_t a_type_id,
  const void *b,
  size_t b_type_id);
bool __ESBMC_tuples_by_member = false;

// Whether an element equals an item of the same type_id and size.
static inline bool __ESBMC_elem_equal(
  const void *elem,
  const void *item,
  size_t type_id,
  size_t size)
{
  if (elem != item && size == 8 && type_id == __ESBMC_float_type_id)
    return __ESBMC_float_is_or_eq(*(const double *)elem, *(const double *)item);
  return __ESBMC_values_equal(elem, item, size);
}

// Whether the element o equals an item of any type_id and size.
static inline bool __ESBMC_item_equal(
  const PyObject *o,
  const void *item,
  size_t type_id,
  size_t size)
{
  bool same_type = o->type_id == type_id;
  if (__ESBMC_tuples_by_member)
  {
    const int equal = __ESBMC_tuple_equal(o->value, o->type_id, item, type_id);
    if (equal < 2)
      return equal;
    same_type = same_type || equal == 3;
  }
  return same_type && o->size == size &&
         __ESBMC_elem_equal(o->value, item, type_id, size);
}

// Default maximum nesting depth to prevent state explosion during symbolic
// execution. This can be overridden via --python-list-compare-depth option.
#define __ESBMC_LIST_DEFAULT_DEPTH 4

// Maximum physical stack size for list comparison (prevents buffer overflow).
// Set to 64 to allow users to increase depth without hitting buffer limits.
#define __ESBMC_LIST_MAX_STACK 64

PyObject *__ESBMC_create_inf_obj()
{
  return NULL;
};

const bool __ESBMC_list_nest_no = false;
const bool __ESBMC_list_nest_yes = true;

PyListObject *__ESBMC_list_create()
{
  PyListObject *l = __ESBMC_alloca(sizeof(PyListObject));
  l->type = &__ESBMC_list_type;
  l->items = __ESBMC_create_inf_obj();
  l->size = 0;
  l->is_tuple = false;
  l->may_nest = &__ESBMC_list_nest_no;
  // Unused by an untyped list, but left unset it is one free pointer per list.
  l->slot = NULL;
  return l;
}

// A list's may_nest points at __ESBMC_list_nest_no until an element that may
// be a nested list is stored. It is a pointer to a constant rather than a
// bool field because symex does not track the fields of a list whose size is
// symbolic, while it does track where a pointer points: while no store
// redirects it, *may_nest folds to false and __ESBMC_list_eq drops its
// nested-list branch, whose reads reinterpret every scalar cell as a list
// pointer (#10023).
static inline void __ESBMC_list_set_may_nest(PyListObject *l)
{
  l->may_nest = &__ESBMC_list_nest_yes;
}

static inline void
__ESBMC_list_may_nest_from(PyListObject *l, const PyListObject *src)
{
  if (*src->may_nest)
    __ESBMC_list_set_may_nest(l);
}

// Is o, an element of l, a nested list? Testing may_nest first lets symex
// settle the question for a list that never held one.
static inline bool __ESBMC_list_elem_is_nested(
  const PyListObject *l,
  const PyObject *o,
  size_t list_type_id)
{
  return *l->may_nest && o->type_id == list_type_id;
}

size_t __ESBMC_list_size(const PyListObject *l)
{
  // Assert the null case rather than folding it to 0 with a conditional: a
  // `l ? l->size : 0` return does not constant-propagate even when l is a
  // concrete address, so every loop bounded by len() -- sum(), max(), the
  // slice lowering -- unwound to --unwind instead of the list's own length
  // (docs/roadmap/symex-dead-work-cost-plan.md W4). An assert keeps the null
  // case reported, which is closer to CPython's TypeError than silently
  // answering 0.
  __ESBMC_assert(l != NULL, "TypeError: object of this type has no len()");
  // The claim above reports the null case; without also assuming it away the
  // read below still runs on the failing path (--multi-property keeps going
  // past a violated claim), dereferencing NULL for a garbage size and a
  // spurious out-of-bounds report downstream.
  __ESBMC_assume(l != NULL);
  return l->size;
}

// bool(l): None is held as the null list. The early return keeps l->size a
// constant for a concrete l, which `l ? l->size : 0` does not.
_Bool __ESBMC_list_truthy(const PyListObject *l)
{
  if (l == NULL)
    return 0;
  return l->size != 0;
}

// ptr_free=1: payload has no pointer field. Pass 0 for opaque or
// pointer-bearing structs. Both take the word-wise 16/24/32-byte paths below:
// memcpy's byte copy cannot rebuild a pointer field, such as the list in a
// tuple nested in a tuple (#10234). ptr_free=2: the payload is one
// pointer (a nested list or an object reference), copied as a pointer so the
// element still names its object; an 8-byte integer copy would rebuild it
// from bytes and every later read through it would range over all objects.
// ptr_free=3: a struct whose every field is a pointer, copied pointer-wise.
// ptr_free=4, 5: a 16-byte struct of a pointer and an integer word,
// in that order (4) or the reverse (5), copied as a typed cell.
// The storage of a pointer payload. A struct, not a bare `void *`, so the cell
// is an object of its own kind and a SAME-OBJECT test between two cells folds.
struct __ESBMC_pointer_cell
{
  void *ptr;
};

struct __ESBMC_pointer_int_cell
{
  void *ptr;
  int64_t value;
};

struct __ESBMC_int_pointer_cell
{
  int64_t value;
  void *ptr;
};

static inline void *__ESBMC_copy_pointer_pair(const void *value, int ptr_free)
{
  if (ptr_free == 4)
  {
    struct __ESBMC_pointer_int_cell *cell =
      __ESBMC_alloca(sizeof(struct __ESBMC_pointer_int_cell));
    *cell = *(const struct __ESBMC_pointer_int_cell *)value;
    return cell;
  }
  struct __ESBMC_int_pointer_cell *cell =
    __ESBMC_alloca(sizeof(struct __ESBMC_int_pointer_cell));
  *cell = *(const struct __ESBMC_int_pointer_cell *)value;
  return cell;
}

static inline void *__ESBMC_copy_value(
  const void *value,
  size_t size,
  size_t type_id,
  size_t float_type_id,
  size_t *out_float_idx,
  int ptr_free)
{
  if (out_float_idx)
    *out_float_idx = 0;

  // None type (NULL pointer with size 0)
  // Don't allocate: return NULL to preserve None semantics
  if (value == NULL && size == 0)
    return NULL;

  // In --ir mode, __ESBMC_alloca returns byte-sorted storage; writing a float
  // (real sort) through any integer cast truncates it. Copy into the global
  // double buffer instead: it is real-sorted and never expires, so the stored
  // pointer stays valid regardless of the caller's scope.
  if (size == 8 && float_type_id != 0 && type_id == float_type_id)
  {
    size_t idx = __ESBMC_float_buf_idx++;
    __ESBMC_float_buf[idx] = *(const double *)value;
    if (out_float_idx)
      *out_float_idx = idx;
    return (void *)&__ESBMC_float_buf[idx];
  }

  if (ptr_free == 2 && size == sizeof(void *))
  {
    struct __ESBMC_pointer_cell *cell =
      __ESBMC_alloca(sizeof(struct __ESBMC_pointer_cell));
    cell->ptr = *(void *const *)value;
    return cell;
  }

  // Under --ir a byte-typed copy keeps only the low 64 bits of an int payload;
  // an int64_t-typed cell keeps its unbounded value (#10543). A copied element
  // comes with ptr_free 0, so an int is told by its type_id; a 7-character str
  // also has 8 bytes and must stay a byte copy.
  if (size == 8 && (ptr_free == 1 || type_id == __ESBMC_int_type_id))
  {
    int64_t *cell = __ESBMC_alloca(sizeof(int64_t));
    *cell = *(const int64_t *)value;
    return cell;
  }

  // Likewise a float. The int's type_id is set under --ir only, which spares
  // the other modes a branch on a symbolic type_id.
  if (
    __ESBMC_int_type_id != SIZE_MAX && size == 8 &&
    type_id == __ESBMC_float_type_id)
  {
    double *cell = __ESBMC_alloca(sizeof(double));
    *cell = *(const double *)value;
    return cell;
  }

  if ((ptr_free | 1) == 5 && size == 16)
    return __ESBMC_copy_pointer_pair(value, ptr_free);

  void *copied = __ESBMC_alloca(size);

  // Branch-free 8-byte-aligned fast paths for the common small sizes. These
  // avoid memcpy's per-byte loop, which blows up incremental-bmc (size unwind
  // iterations per copied element) and, under a tight --unwind, trips the copy
  // loop's unwinding assertion (dict_tuple_key copies a 3-int tuple key at
  // --unwind 3, #4805). Larger payloads fall through to memcpy: a word-wise
  // loop here would unwind --unwind times on every call where size is symbolic
  // (e.g. the list_slice_assign snapshot loop), on top of memcpy's own loop,
  // pushing list-slice-assign past the CI per-test cap for no benefit to any
  // converging test (large-struct copies only appear in tests that stay
  // KNOWNBUG on the symbolic-list scalability wall, #5121).
  switch (size)
  {
  case 8:
    *(uint64_t *)copied = *(const uint64_t *)value;
    break;
  case 16:
    ((uint64_t *)copied)[0] = ((const uint64_t *)value)[0];
    ((uint64_t *)copied)[1] = ((const uint64_t *)value)[1];
    break;
  case 24:
  case 32:
    if (ptr_free == 3)
    {
      // Copied as pointers so each one still names its object; memcpy's byte
      // copy cannot rebuild them (os.walk's tuple[str, list, list], #9162).
      ((void **)copied)[0] = ((void *const *)value)[0];
      ((void **)copied)[1] = ((void *const *)value)[1];
      ((void **)copied)[2] = ((void *const *)value)[2];
      if (size == 32)
        ((void **)copied)[3] = ((void *const *)value)[3];
      break;
    }
    ((uint64_t *)copied)[0] = ((const uint64_t *)value)[0];
    ((uint64_t *)copied)[1] = ((const uint64_t *)value)[1];
    ((uint64_t *)copied)[2] = ((const uint64_t *)value)[2];
    if (size == 32)
      ((uint64_t *)copied)[3] = ((const uint64_t *)value)[3];
    break;
  default:
    memcpy(copied, value, size);
  }

  return copied;
}

bool __ESBMC_list_push(
  PyListObject *l,
  const void *value,
  size_t type_id,
  size_t type_size,
  size_t float_type_id,
  int ptr_free)
{
  // TODO: __ESBMC_obj_cpy
  size_t float_idx = 0;
  void *copied_value = __ESBMC_copy_value(
    value, type_size, type_id, float_type_id, &float_idx, ptr_free);

  // Use a pointer to avoid repeated indexing
  PyObject *item = &l->items[l->size];
  item->value = copied_value;
  item->float_idx = float_idx;
  item->type_id = type_id;
  item->size = type_size;
  l->size++;
  // ptr_free is 1 only for a payload with no pointer, which a list is not.
  if (ptr_free != 1)
    __ESBMC_list_set_may_nest(l);

  // TODO: Nondeterministic failure?
  return true;
}

// Copy a tagged scalar's payload. `size` may be symbolic across branches (e.g.
// int vs str), so this uses a bounded loop rather than __ESBMC_copy_value's
// memcpy fallback, which never finishes unwinding over a symbolic n. A float
// payload goes through __ESBMC_copy_value instead, so the element keeps this
// library's invariant that a float's value lives in __ESBMC_float_buf at
// float_idx -- __ESBMC_list_push_object and __ESBMC_list_push_shallow_sz both
// read it back that way.
static void *__ESBMC_copy_tagged_value(
  const void *value,
  size_t type_id,
  size_t size,
  size_t float_type_id,
  size_t *out_float_idx)
{
  *out_float_idx = 0;

  if (size == 8 && float_type_id != 0 && type_id == float_type_id)
    return __ESBMC_copy_value(
      value, size, type_id, float_type_id, out_float_idx, 0);

  __ESBMC_assert(
    size <= ESBMC_PY_STRNLEN_BOUND,
    "tagged list element exceeds the modelled bound");

  void *copied = __ESBMC_alloca(size);
  for (size_t i = 0; i < ESBMC_PY_STRNLEN_BOUND; ++i)
  {
    if (i >= size)
      break;
    ((char *)copied)[i] = ((const char *)value)[i];
  }
  return copied;
}

// Push an already-tagged scalar's own value/type_id/size.
bool __ESBMC_list_push_tagged(
  PyListObject *l,
  const void *value,
  size_t type_id,
  size_t size,
  size_t float_type_id)
{
  assert(l != NULL);

  size_t float_idx = 0;
  void *copied =
    __ESBMC_copy_tagged_value(value, type_id, size, float_type_id, &float_idx);

  PyObject *item = &l->items[l->size];
  item->value = copied;
  item->float_idx = float_idx;
  item->type_id = type_id;
  item->size = size;
  l->size++;
  return true;
}

bool __ESBMC_list_push_object(
  PyListObject *l,
  PyObject *o,
  size_t float_type_id,
  int ptr_free)
{
  assert(l != NULL);
  assert(o != NULL);
  // For float elements, read from the global float_buf array via a local temp.
  // This avoids the expired-pointer issue of loop-scoped $list_elem symbols,
  // and the local temp ensures the pointer is "fresh" (not stored void*) in
  // --ir.
  if (o->size == 8 && float_type_id != 0 && o->type_id == float_type_id)
  {
    double temp = __ESBMC_float_buf[o->float_idx];
    return __ESBMC_list_push(
      l, (const void *)&temp, o->type_id, o->size, float_type_id, ptr_free);
  }
  return __ESBMC_list_push(
    l, o->value, o->type_id, o->size, float_type_id, ptr_free);
}

// Per-element append for list copy / assignment / slice / concat that handles
// elements stored by reference correctly (esbmc/esbmc#5102).
//
// An element whose payload is a pointer to a shared object must keep that
// pointer, not have its pointee byte-copied. Two such elements exist:
//   * nested lists — the inner PyListObject* is stored in `value`
//     (type_id == list_type_id);
//   * pointer-only payloads stored with size == 0 — e.g. nested dicts inserted
//     via __ESBMC_list_push_dict_ptr (value holds the dict*), and None
//     (value == NULL).
// For these we copy the PyObject record verbatim, preserving the pointer. The
// generic byte-copy would run __ESBMC_copy_value with size == 0 (alloca(0) +
// memcpy of 0 bytes) and drop the stored pointer, so the copied list would read
// garbage. Sharing the reference also matches Python's shallow-copy semantics:
// nested containers are shared, not deep-copied.
//
// Scalar elements (size > 0) must NOT share their buffer: Python subscript
// assignment (l[i] = x) writes through the element's value pointer in place, so
// two lists sharing a scalar buffer would alias. Scalars therefore keep the
// independent byte-copy via __ESBMC_list_push_object.
// Size-aware core: elem_size is the statically-known scalar element byte size
// (0 if unknown). When known, the scalar copy goes straight to
// __ESBMC_list_push with the constant size, so __ESBMC_copy_value takes its
// branch-free fast path instead of the symbolic o->size memcpy loop. elem_size
// == 0 reproduces the original behaviour exactly (copy o->size bytes), so a
// missing size is never wrong.
static bool __ESBMC_list_push_shallow_sz(
  PyListObject *l,
  PyObject *o,
  size_t list_type_id,
  size_t elem_size,
  size_t float_type_id)
{
  assert(l != NULL);
  assert(o != NULL);
  if (__ESBMC_list_elem_is_shared(o, list_type_id))
  {
    l->items[l->size] = *o;
    l->size++;
    __ESBMC_list_set_may_nest(l);
    return true;
  }
  // A float is read back from __ESBMC_float_buf at float_idx. Without a
  // float_type_id the copy gets no entry of its own, so it shares the
  // source's, whose entries are written once, as __ESBMC_list_store_elem and
  // __ESBMC_list_extend do (#10428). float_idx is set in the element's one
  // store: a second store to items[size - 1] made every copy several times
  // slower to solve.
  const void *value = o->value;
  size_t size = elem_size;
  double temp;
  if (elem_size == 0)
  {
    size = o->size;
    // As __ESBMC_list_push_object: a float's value is read from float_buf.
    if (o->size == 8 && float_type_id != 0 && o->type_id == float_type_id)
    {
      temp = __ESBMC_float_buf[o->float_idx];
      value = &temp;
    }
  }
  PyObject *item = &l->items[l->size];
  size_t float_idx;
  item->value =
    __ESBMC_copy_value(value, size, o->type_id, float_type_id, &float_idx, 0);
  item->float_idx = float_type_id != 0 ? float_idx : o->float_idx;
  item->type_id = o->type_id;
  item->size = size;
  l->size++;
  // With list_type_id known, the test above has ruled out a nested list, so
  // may_nest stays as it was.
  if (list_type_id == 0)
    __ESBMC_list_set_may_nest(l);
  return true;
}

// Shallow append for a list of tagged scalars. Their payload width is
// per-element and symbolic after a branch join, and item->value points at the
// payload rather than at the PyObject wrapper, so neither the wrapper's static
// width nor an o->size memcpy is usable here (#7716). Reuses the bounded copy.
bool __ESBMC_list_push_shallow_tagged(
  PyListObject *l,
  PyObject *o,
  size_t list_type_id,
  size_t float_type_id)
{
  assert(l != NULL);
  assert(o != NULL);
  if (__ESBMC_list_elem_is_shared(o, list_type_id))
  {
    l->items[l->size] = *o;
    l->size++;
    __ESBMC_list_set_may_nest(l);
    return true;
  }
  return __ESBMC_list_push_tagged(
    l, o->value, o->type_id, o->size, float_type_id);
}

// elem_size is threaded straight to the size-aware core above: the slice
// lowering knows the source list's element width, and passing it keeps the
// per-element copy off memcpy's byte loop. 0 keeps the previous behaviour.
bool __ESBMC_list_push_shallow(
  PyListObject *l,
  PyObject *o,
  size_t list_type_id,
  size_t elem_size)
{
  // A float copy gets its own __ESBMC_float_buf entry: sharing the source's
  // let a store to one list's element change the other's.
  return __ESBMC_list_push_shallow_sz(
    l, o, list_type_id, elem_size, __ESBMC_float_type_id);
}

// Store a dict pointer directly in the list without byte-copying.
// Used for nested dicts so that pointer identity is preserved in the SMT model.
bool __ESBMC_list_push_dict_ptr(PyListObject *l, void *dict_ptr, size_t type_id)
{
  PyObject *item = &l->items[l->size];
  item->value = dict_ptr;
  item->float_idx = 0;
  item->type_id = type_id;
  item->size = 0;
  l->size++;
  return true;
}

bool __ESBMC_list_set_dict_ptr(
  PyListObject *l,
  size_t index,
  void *dict_ptr,
  size_t type_id)
{
  __ESBMC_assert(l != NULL, "list_set_dict_ptr: list is null");
  __ESBMC_assert(index < l->size, "list_set_dict_ptr: index out of bounds");

  if (l->items[index].type_id != type_id)
    __ESBMC_list_retyped = true;

  PyObject *item = &l->items[index];
  item->value = dict_ptr;
  item->float_idx = 0;
  item->type_id = type_id;
  item->size = 0;
  return true;
}

/* The length to compare one element over: the width the frontend recorded for
 * every element of both lists when it had one, else the element's own size.
 * A read of o->size is symbolic under a loop-carried index, which leaves
 * memcmp's byte loop to unwind unboundedly -- even on a branch that is only
 * explored and never taken (#7691). */
static inline size_t __ESBMC_elem_cmp_size(const PyObject *o, size_t elem_size)
{
  return (elem_size != 0) ? elem_size : o->size;
}

// max_depth, or the default when it is 0, capped at the physical stack size.
static inline size_t __ESBMC_list_eq_depth_limit(size_t max_depth)
{
  size_t depth_limit = max_depth > 0 ? max_depth : __ESBMC_LIST_DEFAULT_DEPTH;
  return depth_limit > __ESBMC_LIST_MAX_STACK ? __ESBMC_LIST_MAX_STACK
                                              : depth_limit;
}

// Exact, as in CPython: widening n alone equates 2^53 + 1 with 2^53.
static inline bool __ESBMC_int_float_eq(int64_t n, double d)
{
  return d >= -0x1p63 && d < 0x1p63 && (int64_t)d == n && d == (double)n;
}

// Whether two lists have one size and are both tuples or both lists: a tuple
// never equals a list, whatever their elements.
static inline bool
__ESBMC_list_same_shape(const PyListObject *a, const PyListObject *b)
{
  return a->size == b->size && a->is_tuple == b->is_tuple;
}

// Whether two elements of the same size but different type_ids are equal.
static bool __ESBMC_retyped_elem_equal(
  const PyObject *a,
  const PyObject *b,
  size_t float_type_id,
  size_t size)
{
  // size == 0 means a dict pointer or None element — stored by pointer
  // identity, not byte content, so cross-type-id comparison is unsound.
  if (a->size == 0)
    return false;

  // int-vs-float: Python compares numerically (1 == 1.0), but the two
  // store different bit patterns, so a byte compare would wrongly differ.
  // Triggered when exactly one side is a float (sizes already match here,
  // and float/int elements are both 8 bytes). For ==, float_type_id is
  // derived by the frontend from top-level element types only, so this
  // numeric path does not reach nested mixed int/float lists.
  const bool a_float = a->type_id == float_type_id;
  if (
    float_type_id != 0 && a->size == 8 &&
    a_float != (b->type_id == float_type_id))
    return __ESBMC_int_float_eq(
      *(const int64_t *)(a_float ? b->value : a->value),
      *(const double *)(a_float ? a->value : b->value));

  return __ESBMC_values_equal(a->value, b->value, size);
}

bool __ESBMC_list_eq(
  const PyListObject *l1,
  const PyListObject *l2,
  size_t list_type_id,
  size_t max_depth,
  size_t float_type_id,
  size_t elem_size)
{
  // Quick checks
  if (!l1 || !l2)
    return false;
  if (__ESBMC_same_object(l1, l2))
    return true;
  if (!__ESBMC_list_same_shape(l1, l2))
    return false;

  const size_t depth_limit = __ESBMC_list_eq_depth_limit(max_depth);

  // An explicit stack rather than recursion keeps symex from unrolling a
  // recursive call. The pair being compared lives in scalars and only the
  // suspended outer pairs go on the stack: a read of the stack arrays does
  // not constant-propagate once a pointer stored in them is not a literal
  // address, so a flat list compared through them lost its object and every
  // element width became symbolic.
  const PyListObject *stack_a[__ESBMC_LIST_MAX_STACK];
  const PyListObject *stack_b[__ESBMC_LIST_MAX_STACK];
  size_t stack_idx[__ESBMC_LIST_MAX_STACK];
  int top = 0;

  const PyListObject *cur_a = l1;
  const PyListObject *cur_b = l2;
  size_t idx = 0;

  while (1)
  {
    // Finished comparing this list pair? Resume the enclosing one.
    if (idx >= cur_a->size)
    {
      if (top == 0)
        break;
      top--;
      cur_a = stack_a[top];
      cur_b = stack_b[top];
      idx = stack_idx[top];
      continue;
    }

    const PyObject *a = &cur_a->items[idx];
    const PyObject *b = &cur_b->items[idx];
    idx++;

    // Same pointer => elements equal
    if (a->value == b->value)
      continue;

    // Validation checks
    if (!a->value || !b->value)
      return false;
    if (__ESBMC_tuples_by_member)
    {
      const int equal =
        __ESBMC_tuple_equal(a->value, a->type_id, b->value, b->type_id);
      if (equal == 0)
        return false;
      if (equal == 1)
        continue;
    }
    if (a->size != b->size)
      return false;

    // When type IDs differ (e.g., void*/Any vs int from recursive generator
    // parameter type erasure), fall back to byte-wise value comparison.
    // This is safe because Any elements store the same bit pattern as the
    // original concrete-typed elements (the value, not a pointer to it).
    if (a->type_id != b->type_id)
    {
      if (!__ESBMC_retyped_elem_equal(
            a, b, float_type_id, __ESBMC_elem_cmp_size(a, elem_size)))
        return false;
      continue;
    }

    // Check if elements are nested lists
    if (__ESBMC_list_elem_is_nested(cur_a, a, list_type_id))
    {
      const PyListObject *nested_a = *(const PyListObject **)a->value;
      const PyListObject *nested_b = *(const PyListObject **)b->value;

      // Quick checks for nested lists
      if (!nested_a || !nested_b)
        return false;
      if (__ESBMC_same_object(nested_a, nested_b))
        continue;
      if (!__ESBMC_list_same_shape(nested_a, nested_b))
        return false;

      // Check depth limit and report if exceeded
      if ((size_t)top + 1 >= depth_limit)
      {
        // List depth unwinding assertion: similar to loop unwinding assertions.
        // If this fires, increase depth with --python-list-compare-depth
        // option.
        __ESBMC_assert(
          0,
          "list comparison depth limit exceeded "
          "(use --python-list-compare-depth to increase)");
        // Note: return is needed to stop symbolic execution on this path
        return false;
      }

      // Suspend this pair and descend into the nested one
      stack_a[top] = cur_a;
      stack_b[top] = cur_b;
      stack_idx[top] = idx;
      top++;
      cur_a = nested_a;
      cur_b = nested_b;
      idx = 0;
    }
    else
    {
      // Primitive comparison - use optimized version (no memcmp loop).
      if (!__ESBMC_elem_equal(
            a->value,
            b->value,
            a->type_id,
            __ESBMC_elem_cmp_size(a, elem_size)))
        return false;
    }
  }
  return true;
}

// Element-wise equality for two lists of tagged scalars (#7723). A tag only
// ever holds a bool, int, float or str, so there is no nesting to walk and no
// depth stack; and its payload width is symbolic after a branch join, so the
// byte compare has to be the bounded one __python_scalar_eq_obj already
// implements rather than __ESBMC_values_equal's memcmp fallback.
bool __ESBMC_list_eq_tagged(
  const PyListObject *l1,
  const PyListObject *l2,
  size_t num_type_id,
  size_t bool_type_id,
  size_t float_type_id)
{
  if (!l1 || !l2)
    return false;
  if (__ESBMC_same_object(l1, l2))
    return true;
  if (l1->size != l2->size)
    return false;

  for (size_t i = 0; i < l1->size; ++i)
  {
    const PyObject *a = &l1->items[i];
    const PyObject *b = &l2->items[i];
    const bool equal =
      a->type_id == float_type_id && b->type_id == float_type_id
        ? __ESBMC_float_is_or_eq(
            *(const double *)a->value, *(const double *)b->value)
        : __python_scalar_eq_obj(
            a, b, num_type_id, bool_type_id, float_type_id);
    if (!equal)
      return false;
  }
  return true;
}

// Order-insensitive set equality: compare by value only.
bool __ESBMC_list_set_eq(
  const PyListObject *l1,
  const PyListObject *l2,
  size_t int_id,
  size_t float_id,
  size_t bool_id)
{
  if (!l1 || !l2)
    return false;
  if (__ESBMC_same_object(l1, l2))
    return true;
  if (l1->size != l2->size)
    return false;

  size_t n = l1->size;
  if (n == 0)
    return true;

  // Track which elements in l2 have been matched.
  bool *matched = (bool *)__ESBMC_alloca(n * sizeof(bool));
  size_t i = 0;
  while (i < n)
  {
    matched[i] = false;
    ++i;
  }

  i = 0;
  while (i < n)
  {
    const PyObject *a = &l1->items[i];
    const bool a_num =
      a->type_id == int_id || a->type_id == float_id || a->type_id == bool_id;
    bool found = false;

    size_t j = 0;
    while (j < n)
    {
      if (matched[j])
      {
        ++j;
        continue;
      }

      // 1, 1.0 and True are one element; anything else matches by its bytes.
      const PyObject *b = &l2->items[j];
      const bool b_num =
        b->type_id == int_id || b->type_id == float_id || b->type_id == bool_id;
      if (
        a->type_id == float_id && b->type_id == float_id
          ? __ESBMC_float_is_or_eq(
              *(const double *)a->value, *(const double *)b->value)
        : a_num || b_num
          ? __python_scalar_eq_obj(a, b, int_id, bool_id, float_id)
          : __ESBMC_item_equal(a, b->value, b->type_id, b->size))
      {
        matched[j] = true;
        found = true;
        break;
      }
      ++j;
    }

    if (!found)
      return false;
    ++i;
  }

  return true;
}

PyObject *__ESBMC_list_at(PyListObject *l, size_t index)
{
  __ESBMC_assert(index < l->size, "IndexError: out-of-bounds read in list");
  return &l->items[index];
}

/* Typed lists (#10451). A list the frontend proves holds only ints keeps
 * them in `slot`, an infinite array of int64, instead of one untyped cell per
 * element. Reads and writes then select one array element, with no pointer
 * per element and no byte offsets. The frontend's gate decides which lists
 * qualify. Every operation on such a list is one of the __ESBMC_tlist_*
 * functions below or a direct `slot[i]` access the converter emits. */

/* Symex binds the result to a fresh infinite array of PySlot. */
PySlot *__ESBMC_create_inf_slots()
{
  return NULL;
}

PyListObject *__ESBMC_tlist_create()
{
  PyListObject *l = __ESBMC_alloca(sizeof(PyListObject));
  l->type = &__ESBMC_list_type;
  l->items = NULL;
  l->size = 0;
  l->is_tuple = false;
  l->may_nest = &__ESBMC_list_nest_no;
  l->slot = __ESBMC_create_inf_slots();
  return l;
}

void __ESBMC_tlist_push(PyListObject *l, long long value);

/* _nondet_size(max_size): a size in [0, max_size]. Test-case generation
 * reads the list's length from this function's nondet. */
long long __ESBMC_tlist_nondet_size(long long max_size)
{
  long long size = nondet_long();
  __ESBMC_assume(size >= 0);
  __ESBMC_assume(size <= max_size);
  return size;
}

/* One element of _nondet_list_int: nondet_int(), which never returns the
 * smallest int unless ints are unbounded (#9923). Test-case generation reads
 * the element from this function's nondet. */
static void __ESBMC_tlist_nondet_push(PyListObject *l, bool exclude_min)
{
  long long value = nondet_long();
  if (exclude_min)
    __ESBMC_assume(value != LLONG_MIN);
  __ESBMC_tlist_push(l, value);
}

/* The list _nondet_list_int(max_size) builds, with the same loops: the first
 * is unwound in full for up to 8 elements, so the builder does not decide how
 * deep the program is explored, and the rest come from an ordinary loop. */
PyListObject *__ESBMC_tlist_nondet(long long max_size, bool exclude_min)
{
  PyListObject *l = __ESBMC_tlist_create();
  long long size = __ESBMC_tlist_nondet_size(max_size);
  long long i = 0;
  __ESBMC_unroll(8);
  while (i < 8 && i < size)
  {
    __ESBMC_tlist_nondet_push(l, exclude_min);
    i++;
  }
  if (max_size > 8)
    while (i < size)
    {
      __ESBMC_tlist_nondet_push(l, exclude_min);
      i++;
    }
  return l;
}

void __ESBMC_tlist_push(PyListObject *l, long long value)
{
  l->slot[l->size].v = value;
  l->size++;
}

/* a + b: a fresh list holding the elements of a, then those of b. */
PyListObject *__ESBMC_tlist_concat(const PyListObject *a, const PyListObject *b)
{
  PyListObject *l = __ESBMC_tlist_create();
  size_t i = 0;
  while (i < a->size)
  {
    __ESBMC_tlist_push(l, a->slot[i].v);
    i++;
  }
  i = 0;
  while (i < b->size)
  {
    __ESBMC_tlist_push(l, b->slot[i].v);
    i++;
  }
  return l;
}

/* [value] * count: empty for a count below one, as in CPython. As in
 * __ESBMC_tlist_nondet, the first 8 elements come from a loop unwound in
 * full, so a small constant count does not depend on the unwinding bound,
 * as it does not for an untyped list. */
PyListObject *__ESBMC_tlist_repeat(long long value, long long count)
{
  PyListObject *l = __ESBMC_tlist_create();
  long long i = 0;
  __ESBMC_unroll(8);
  while (i < 8 && i < count)
  {
    __ESBMC_tlist_push(l, value);
    i++;
  }
  while (i < count)
  {
    __ESBMC_tlist_push(l, value);
    i++;
  }
  return l;
}

/* The element __ESBMC_list_at would return, with the same claim. */
PySlot *__ESBMC_tlist_at(PyListObject *l, size_t index)
{
  __ESBMC_assert(index < l->size, "IndexError: out-of-bounds read in list");
  return &l->slot[index];
}

/* One comparator of a sorting network over (valid, value) pairs, valid
 * ones first: *a gets the pair that comes first. */
static inline void __ESBMC_tlist_order(
  bool *va,
  long long *a,
  bool *vb,
  long long *b,
  bool reverse)
{
  bool swap = *vb && (!*va || (reverse ? *b > *a : *b < *a));
  bool vx = *va;
  long long x = *a;
  *va = swap ? *vb : vx;
  *a = swap ? *b : x;
  *vb = swap ? vx : *vb;
  *b = swap ? x : *b;
}

#define __ESBMC_TLIST_ORDER(i, j)                                              \
  __ESBMC_tlist_order(&ok##i, &v##i, &ok##j, &v##j, reverse)

/* sorted(src) or sorted(src, reverse=True), as a fresh typed list. Equal ints
 * are indistinguishable, so stability needs no care. Up to 8 elements go
 * through a fixed 19-comparator network in which the unused slots sort last,
 * so the sort adds no loop and no path. Longer lists use an insertion sort. */
PyListObject *__ESBMC_tlist_sorted(const PyListObject *src, bool reverse)
{
  PyListObject *l = __ESBMC_tlist_create();
  size_t n = src->size;
  l->size = n;
  if (n > 8)
  {
    size_t i = 0;
    while (i < n)
    {
      l->slot[i].v = src->slot[i].v;
      i++;
    }
    i = 1;
    while (i < n)
    {
      long long x = l->slot[i].v;
      size_t j = i;
      while (j > 0 && (reverse ? l->slot[j - 1].v < x : l->slot[j - 1].v > x))
      {
        l->slot[j].v = l->slot[j - 1].v;
        j--;
      }
      l->slot[j].v = x;
      i++;
    }
    return l;
  }

  bool ok0 = n > 0, ok1 = n > 1, ok2 = n > 2, ok3 = n > 3;
  bool ok4 = n > 4, ok5 = n > 5, ok6 = n > 6, ok7 = n > 7;
  long long v0 = src->slot[0].v, v1 = src->slot[1].v;
  long long v2 = src->slot[2].v, v3 = src->slot[3].v;
  long long v4 = src->slot[4].v, v5 = src->slot[5].v;
  long long v6 = src->slot[6].v, v7 = src->slot[7].v;
  __ESBMC_TLIST_ORDER(0, 2);
  __ESBMC_TLIST_ORDER(1, 3);
  __ESBMC_TLIST_ORDER(4, 6);
  __ESBMC_TLIST_ORDER(5, 7);
  __ESBMC_TLIST_ORDER(0, 4);
  __ESBMC_TLIST_ORDER(1, 5);
  __ESBMC_TLIST_ORDER(2, 6);
  __ESBMC_TLIST_ORDER(3, 7);
  __ESBMC_TLIST_ORDER(0, 1);
  __ESBMC_TLIST_ORDER(2, 3);
  __ESBMC_TLIST_ORDER(4, 5);
  __ESBMC_TLIST_ORDER(6, 7);
  __ESBMC_TLIST_ORDER(2, 4);
  __ESBMC_TLIST_ORDER(3, 5);
  __ESBMC_TLIST_ORDER(1, 4);
  __ESBMC_TLIST_ORDER(3, 6);
  __ESBMC_TLIST_ORDER(1, 2);
  __ESBMC_TLIST_ORDER(3, 4);
  __ESBMC_TLIST_ORDER(5, 6);
  l->slot[0].v = v0;
  l->slot[1].v = v1;
  l->slot[2].v = v2;
  l->slot[3].v = v3;
  l->slot[4].v = v4;
  l->slot[5].v = v5;
  l->slot[6].v = v6;
  l->slot[7].v = v7;
  return l;
}

#undef __ESBMC_TLIST_ORDER

/* The typed list of the character codes of s[0..n), for a nondet str whose
 * buffer holds cap characters, n <= cap <= 64. The copy is straight-line. */
PyListObject *__ESBMC_tlist_from_chars(const char *s, size_t n, size_t cap)
{
  PyListObject *l = __ESBMC_tlist_create();
  size_t i = 0;
  __ESBMC_unroll(64);
  while (i < cap)
  {
    l->slot[i].v = s[i];
    i++;
  }
  l->size = n;
  return l;
}

/* A typed dict holds each entry as its key, then its value, in a typed list,
 * in insertion order. A key is one int, or a tuple of arity ints (at most
 * two, the second passed in k1). The slot of key's value, or NULL when key is
 * absent. The first 16 entries are one formula with no path per entry; a dict
 * with more scans the rest in a loop. */
PySlot *
__ESBMC_tdict_at(PyListObject *d, size_t arity, long long k0, long long k1)
{
  size_t n = d->size;
  size_t stride = arity + 1;
  size_t at = 0;
  size_t e = 0;
  __ESBMC_unroll(16);
  while (e < 16)
  {
    size_t i = e * stride;
    at = i < n && d->slot[i].v == k0 && (arity < 2 || d->slot[i + 1].v == k1)
           ? i + arity
           : at;
    e++;
  }
  size_t i = 16 * stride;
  while (i < n)
  {
    at = d->slot[i].v == k0 && (arity < 2 || d->slot[i + 1].v == k1) ? i + arity
                                                                     : at;
    i += stride;
  }
  return at ? &d->slot[at] : NULL;
}

/* A Counter's d[key]: its value, or 0 when key is absent. */
long long
__ESBMC_tdict_get0(PyListObject *d, size_t arity, long long k0, long long k1)
{
  PySlot *slot = __ESBMC_tdict_at(d, arity, k0, k1);
  return slot ? slot->v : 0;
}

/* max(d.values()) of a non-empty typed dict, read as for __ESBMC_tdict_at. */
long long __ESBMC_tdict_max(const PyListObject *d, size_t arity)
{
  size_t n = d->size;
  size_t stride = arity + 1;
  long long r = d->slot[arity].v;
  size_t e = 1;
  __ESBMC_unroll(15);
  while (e < 16)
  {
    size_t i = e * stride + arity;
    r = i < n && d->slot[i].v > r ? d->slot[i].v : r;
    e++;
  }
  size_t i = 16 * stride + arity;
  while (i < n)
  {
    r = d->slot[i].v > r ? d->slot[i].v : r;
    i += stride;
  }
  return r;
}

/* d[key] = value: overwrite key's value, or append the entry. */
void __ESBMC_tdict_set(
  PyListObject *d,
  long long value,
  size_t arity,
  long long k0,
  long long k1)
{
  PySlot *slot = __ESBMC_tdict_at(d, arity, k0, k1);
  if (slot)
  {
    slot->v = value;
    return;
  }
  __ESBMC_tlist_push(d, k0);
  if (arity > 1)
    __ESBMC_tlist_push(d, k1);
  __ESBMC_tlist_push(d, value);
}

/* max(l), or min(l) when is_min, of a non-empty typed list. The first 8
 * elements are one formula with no path per element: an element at or past
 * the size does not take part. Longer lists scan the rest in a loop. */
long long __ESBMC_tlist_extremum(const PyListObject *l, bool is_min)
{
  size_t n = l->size;
  long long r = l->slot[0].v;
  size_t i = 1;
  __ESBMC_unroll(7);
  while (i < 8)
  {
    long long v = l->slot[i].v;
    r = i < n && (is_min ? v < r : v > r) ? v : r;
    i++;
  }
  while (i < n)
  {
    long long v = l->slot[i].v;
    r = (is_min ? v < r : v > r) ? v : r;
    i++;
  }
  return r;
}

/* The untyped list holding the elements of typed list t, for a use of a
 * typed list's sorted copy that the typed model does not implement. */
PyListObject *__ESBMC_tlist_to_list(const PyListObject *t, size_t int_type_id)
{
  PyListObject *l = __ESBMC_list_create();
  size_t i = 0;
  while (i < t->size)
  {
    __ESBMC_list_push(l, &t->slot[i].v, int_type_id, sizeof(long long), 0, 1);
    i++;
  }
  return l;
}

/* One bound of a slice with a nonzero step, clamped as
 * PySlice_AdjustIndices does to a list of `size` elements. */
static long long
__ESBMC_tlist_clamp(long long size, long long bound, long long step)
{
  if (bound < 0)
  {
    bound += size;
    if (bound < 0)
      bound = step < 0 ? -1 : 0;
  }
  else if (bound >= size)
    bound = step < 0 ? size - 1 : size;
  return bound;
}

/* The clamped *start and *stop of a slice with a nonzero step, and its
 * length. A bound the program leaves out (has_* false) takes the value
 * PySlice_Unpack's default clamps to, without passing that default's extreme
 * value through any arithmetic. */
static long long __ESBMC_tlist_slice_length(
  long long size,
  bool has_start,
  long long *start,
  bool has_stop,
  long long *stop,
  long long step)
{
  *start = has_start  ? __ESBMC_tlist_clamp(size, *start, step)
           : step < 0 ? size - 1
                      : 0;
  *stop = has_stop   ? __ESBMC_tlist_clamp(size, *stop, step)
          : step < 0 ? -1
                     : size;
  if (step < 0)
    return *stop < *start ? (*start - *stop - 1) / -step + 1 : 0;
  return *start < *stop ? (*stop - *start - 1) / step + 1 : 0;
}

/* l[start:stop:step], step != 0, as a fresh typed list: an element-wise copy
 * from l's slots, with no cell per element. list(l) and l.copy() are
 * l[::1]. */
PyListObject *__ESBMC_tlist_slice(
  const PyListObject *l,
  bool has_start,
  long long start,
  bool has_stop,
  long long stop,
  long long step)
{
  long long n = __ESBMC_tlist_slice_length(
    l->size, has_start, &start, has_stop, &stop, step);
  PyListObject *r = __ESBMC_tlist_create();
  for (long long j = 0; j < n; j++)
    r->slot[j].v = l->slot[start + j * step].v;
  r->size = n;
  return r;
}

/* The same slice as an untyped list, for a result the frontend's gate leaves
 * untyped: each element is pushed as an int whose type hash is
 * int_type_id. */
PyListObject *__ESBMC_tlist_slice_untyped(
  const PyListObject *l,
  bool has_start,
  long long start,
  bool has_stop,
  long long stop,
  long long step,
  size_t int_type_id)
{
  long long n = __ESBMC_tlist_slice_length(
    l->size, has_start, &start, has_stop, &stop, step);
  PyListObject *r = __ESBMC_list_create();
  for (long long j = 0; j < n; j++)
    __ESBMC_list_push(
      r, &l->slot[start + j * step].v, int_type_id, sizeof(long long), 0, 1);
  return r;
}

/* l[start:stop:step] for an untyped list and a nonzero step only known at
 * run time, as the frontend's constant-step slice copies it: each element
 * is pushed shallow, by __ESBMC_list_push_shallow_tagged when tagged. */
PyListObject *__ESBMC_list_slice_step(
  PyListObject *l,
  bool has_start,
  long long start,
  bool has_stop,
  long long stop,
  long long step,
  size_t list_type_id,
  bool tagged,
  size_t last_arg)
{
  long long n = __ESBMC_tlist_slice_length(
    l->size, has_start, &start, has_stop, &stop, step);
  PyListObject *r = __ESBMC_list_create();
  // n never exceeds l->size, which bounds the loop when n is symbolic.
  for (size_t j = 0; j < l->size && j < (size_t)n; j++)
  {
    PyObject *o = &l->items[start + (long long)j * step];
    if (tagged)
      __ESBMC_list_push_shallow_tagged(r, o, list_type_id, last_arg);
    else
      __ESBMC_list_push_shallow(r, o, list_type_id, last_arg);
  }
  return r;
}

/* l.extend(m): m's elements appended to l. m may be l itself, so its size
 * is read first. As in __ESBMC_tlist_repeat, the first 8 elements come from
 * a loop unwound in full. */
void __ESBMC_tlist_extend(PyListObject *l, const PyListObject *m)
{
  size_t n = m->size;
  size_t base = l->size;
  size_t i = 0;
  __ESBMC_unroll(8);
  while (i < 8 && i < n)
  {
    l->slot[base + i].v = m->slot[i].v;
    i++;
  }
  while (i < n)
  {
    l->slot[base + i].v = m->slot[i].v;
    i++;
  }
  l->size = base + n;
}

/* a == b, element by element over a's size. The first 8 elements are one
 * formula with no path per element: an element at or past the size does not
 * take part. Longer lists compare the rest in a loop. */
bool __ESBMC_tlist_eq(const PyListObject *a, const PyListObject *b)
{
  size_t n = a->size;
  bool eq = n == b->size;
  size_t i = 0;
  __ESBMC_unroll(8);
  while (i < 8)
  {
    eq = eq && (i >= n || a->slot[i].v == b->slot[i].v);
    i++;
  }
  while (i < n)
  {
    eq = eq && a->slot[i].v == b->slot[i].v;
    i++;
  }
  return eq;
}

/* list(range(start, stop)): the ints from start up to stop, none when stop
 * is not above start. As in __ESBMC_tlist_repeat, the first 8 come from a
 * loop unwound in full. */
PyListObject *__ESBMC_tlist_range(long long start, long long stop)
{
  PyListObject *l = __ESBMC_tlist_create();
  long long v = start;
  __ESBMC_unroll(8);
  while (v - start < 8 && v < stop)
  {
    __ESBMC_tlist_push(l, v);
    v++;
  }
  while (v < stop)
  {
    __ESBMC_tlist_push(l, v);
    v++;
  }
  return l;
}

/* heapq on a typed list, as CPython's Lib/heapq.py sifts it, so the slots
 * hold the same elements in the same order. The sifts take the slots and
 * the size, so each access is one array element. */
static void __ESBMC_tlist_siftdown(PySlot *slot, size_t startpos, size_t pos)
{
  long long newitem = slot[pos].v;
  while (pos > startpos)
  {
    size_t parentpos = (pos - 1) >> 1;
    long long parent = slot[parentpos].v;
    if (!(newitem < parent))
      break;
    slot[pos].v = parent;
    pos = parentpos;
  }
  slot[pos].v = newitem;
}

static void __ESBMC_tlist_siftup(PySlot *slot, size_t endpos, size_t pos)
{
  size_t startpos = pos;
  long long newitem = slot[pos].v;
  size_t childpos = (pos << 1) + 1;
  while (childpos < endpos)
  {
    size_t rightpos = childpos + 1;
    if (rightpos < endpos && !(slot[childpos].v < slot[rightpos].v))
      childpos = rightpos;
    slot[pos].v = slot[childpos].v;
    pos = childpos;
    childpos = (pos << 1) + 1;
  }
  slot[pos].v = newitem;
  __ESBMC_tlist_siftdown(slot, startpos, pos);
}

void __ESBMC_tlist_heapify(PyListObject *heap)
{
  PySlot *slot = heap->slot;
  size_t n = heap->size;
  size_t i = n >> 1;
  while (i > 0)
  {
    i--;
    __ESBMC_tlist_siftup(slot, n, i);
  }
}

/* heappop of a non-empty heap; the frontend raises IndexError on an empty
 * one first. */
long long __ESBMC_tlist_heappop(PyListObject *heap)
{
  PySlot *slot = heap->slot;
  size_t n = heap->size - 1;
  heap->size = n;
  long long lastelt = slot[n].v;
  if (n == 0)
    return lastelt;
  long long returnitem = slot[0].v;
  slot[0].v = lastelt;
  __ESBMC_tlist_siftup(slot, n, 0);
  return returnitem;
}

long long __ESBMC_tlist_heappushpop(PyListObject *heap, long long item)
{
  PySlot *slot = heap->slot;
  size_t n = heap->size;
  if (n == 0 || !(slot[0].v < item))
    return item;
  long long smallest = slot[0].v;
  slot[0].v = item;
  __ESBMC_tlist_siftup(slot, n, 0);
  return smallest;
}

/* l[start:stop:step] = src for typed lists, as __ESBMC_list_slice_assign
 * does it over the slots: a step of 1 replaces the slice with all of src,
 * shifting the tail, and any other step needs src as long as the slice. The
 * frontend lowers a literal zero step to its ValueError before the call.
 * Bounds are passed as for __ESBMC_tlist_slice. */
void __ESBMC_tlist_slice_assign(
  PyListObject *l,
  bool has_start,
  long long start,
  bool has_stop,
  long long stop,
  long long step,
  const PyListObject *src)
{
  long long size = l->size;
  long long n =
    __ESBMC_tlist_slice_length(size, has_start, &start, has_stop, &stop, step);
  if (src == l)
    src = __ESBMC_tlist_slice(l, false, 0, false, 0, 1);
  long long m = src->size;
  if (step == 1)
  {
    if (m < n)
      for (long long k = start + n; k < size; k++)
        l->slot[k - n + m].v = l->slot[k].v;
    else if (m > n)
      for (long long k = size - 1; k >= start + n; k--)
        l->slot[k - n + m].v = l->slot[k].v;
    l->size = size - n + m;
  }
  else
    __ESBMC_assert(
      m == n,
      "ValueError: attempt to assign sequence of different size to extended "
      "slice");
  long long writes = step != 1 && n < m ? n : m;
  for (long long j = 0; j < writes; j++)
    l->slot[start + j * step].v = src->slot[j].v;
}

bool __ESBMC_list_set_at(
  PyListObject *l,
  size_t index,
  const void *value,
  size_t type_id,
  size_t type_size,
  size_t float_type_id,
  int ptr_free)
{
  __ESBMC_assert(l != NULL, "list_set_at: list is null");
  __ESBMC_assert(
    index < l->size, "IndexError: list_set_at: index out of bounds");

  size_t float_idx = 0;
  void *copied_value = __ESBMC_copy_value(
    value, type_size, type_id, float_type_id, &float_idx, ptr_free);

  if (l->items[index].type_id != type_id)
    __ESBMC_list_retyped = true;

  // Update the element at the given index
  l->items[index].value = copied_value;
  l->items[index].float_idx = float_idx;
  l->items[index].type_id = type_id;
  l->items[index].size = type_size;
  if (ptr_free != 1)
    __ESBMC_list_set_may_nest(l);

  return true;
}

// Stores a str that nothing writes to, such as the element of a list, without
// the copy list_set_at makes: a sort that swaps symbolic strs would nest them.
bool __ESBMC_list_set_str(
  PyListObject *l,
  size_t index,
  const void *value,
  size_t type_id,
  size_t type_size)
{
  __ESBMC_assert(l != NULL, "list_set_at: list is null");
  __ESBMC_assert(
    index < l->size, "IndexError: list_set_at: index out of bounds");

  l->items[index].value = (void *)value;
  l->items[index].float_idx = 0;
  l->items[index].type_id = type_id;
  l->items[index].size = type_size;
  return true;
}

bool __ESBMC_list_insert(
  PyListObject *l,
  int64_t index,
  const void *value,
  size_t type_id,
  size_t type_size,
  size_t float_type_id,
  int ptr_free)
{
  // Normalize a Python insert index: a negative index counts from the end and
  // the result is clamped to [0, size]. insert() never raises for an
  // out-of-range index (CPython): l.insert(-1, x) inserts before the last
  // element, l.insert(len, x)/beyond appends, and a too-negative index clamps
  // to the front.
  int64_t n = (int64_t)l->size;
  if (index < 0)
  {
    index += n;
    if (index < 0)
      index = 0;
  }

  // If index is at or beyond the end, just append.
  if (index >= n)
    return __ESBMC_list_push(
      l, value, type_id, type_size, float_type_id, ptr_free);

  size_t float_idx = 0;
  void *copied_value = __ESBMC_copy_value(
    value, type_size, type_id, float_type_id, &float_idx, ptr_free);

  // TODO: there oughta be a better way to do this
  size_t i = l->size;
  while (i > index)
  {
    l->items[i] = l->items[i - 1];
    i--;
  }

  // Insert the new element
  l->items[index].value = copied_value;
  l->items[index].float_idx = float_idx;
  l->items[index].type_id = type_id;
  l->items[index].size = type_size;
  l->size++;
  if (ptr_free != 1)
    __ESBMC_list_set_may_nest(l);
  return true;
}

// Insert variant of __ESBMC_list_push_tagged. Index normalisation matches
// __ESBMC_list_insert.
bool __ESBMC_list_insert_tagged(
  PyListObject *l,
  int64_t index,
  const void *value,
  size_t type_id,
  size_t size,
  size_t float_type_id)
{
  int64_t n = (int64_t)l->size;
  if (index < 0)
  {
    index += n;
    if (index < 0)
      index = 0;
  }

  if (index >= n)
    return __ESBMC_list_push_tagged(l, value, type_id, size, float_type_id);

  size_t float_idx = 0;
  void *copied =
    __ESBMC_copy_tagged_value(value, type_id, size, float_type_id, &float_idx);

  size_t i = l->size;
  while (i > (size_t)index)
  {
    l->items[i] = l->items[i - 1];
    i--;
  }

  l->items[index].value = copied;
  l->items[index].float_idx = float_idx;
  l->items[index].type_id = type_id;
  l->items[index].size = size;
  l->size++;
  return true;
}

bool __ESBMC_list_contains(
  const PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  if (!l)
    return false;

  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];

    // A NULL item is None, stored with size 0. Its type id is that of any
    // pointer, such as a class instance.
    if (!item)
    {
      if (elem->type_id == item_type_id && elem->size == item_size)
        return true;
      ++i;
      continue;
    }

    // TODO: Not sure if this works for recursive types
    if (__ESBMC_item_equal(elem, item, item_type_id, item_size))
      return true;

    ++i;
  }
  return false;
}

// `s in l` for a str or None s (NULL) and a list l of str and None values. A
// `str | None` value is held in a pointer cell, whose bytes
// __ESBMC_list_contains would compare instead of the str or None in it
// (#13474, #13475).
bool __ESBMC_list_contains_opt_str(
  const PyListObject *l,
  const char *s,
  size_t ptr_type_id,
  size_t str_type_id)
{
  if (!l)
    return false;

  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];
    const bool is_str = elem->type_id == str_type_id;
    // A None is stored with size 0, a `str | None` as a cell.
    const bool is_ptr = elem->type_id == ptr_type_id &&
                        (elem->size == 0 || elem->size == sizeof(char *));
    const char *e =
      is_str ? (const char *)elem->value
      : is_ptr && elem->size != 0
        ? (const char *)((const struct __ESBMC_pointer_cell *)elem->value)->ptr
        : NULL;
    if (
      (is_str || is_ptr) && (e == s || (e && s && __python_str_cmp(e, s) == 0)))
      return true;
    ++i;
  }
  return false;
}

// A list-valued item matches an element that is a list equal to it, not one
// whose stored pointer bytes match (#9960).
static inline bool __ESBMC_list_elem_eq_list(
  const PyObject *elem,
  const PyListObject *item,
  size_t list_type_id,
  size_t max_depth,
  size_t float_type_id)
{
  return elem->type_id == list_type_id &&
         elem->size == sizeof(PyListObject *) &&
         __ESBMC_list_eq(
           *(const PyListObject **)elem->value,
           item,
           list_type_id,
           max_depth,
           float_type_id,
           0);
}

// l.index(item) for a list-valued item, or SIZE_MAX when absent.
size_t __ESBMC_list_find_list(
  const PyListObject *l,
  const PyListObject *item,
  size_t list_type_id,
  size_t max_depth,
  size_t float_type_id)
{
  if (!l || !item)
    return SIZE_MAX;

  size_t i = 0;
  while (i < l->size)
  {
    if (
      __ESBMC_list_elem_eq_list(
        &l->items[i], item, list_type_id, max_depth, float_type_id))
      return i;
    ++i;
  }
  return SIZE_MAX;
}

bool __ESBMC_list_contains_list(
  const PyListObject *l,
  const PyListObject *item,
  size_t list_type_id,
  size_t max_depth,
  size_t float_type_id)
{
  return __ESBMC_list_find_list(
           l, item, list_type_id, max_depth, float_type_id) != SIZE_MAX;
}

size_t __ESBMC_list_count_list(
  const PyListObject *l,
  const PyListObject *item,
  size_t list_type_id,
  size_t max_depth,
  size_t float_type_id)
{
  if (!l || !item)
    return 0;

  size_t cnt = 0;
  size_t i = 0;
  while (i < l->size)
  {
    if (
      __ESBMC_list_elem_eq_list(
        &l->items[i], item, list_type_id, max_depth, float_type_id))
      ++cnt;
    ++i;
  }
  return cnt;
}

size_t __ESBMC_list_count(
  const PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  if (!l || !item)
    return 0;

  size_t cnt = 0;
  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];
    if (__ESBMC_item_equal(elem, item, item_type_id, item_size))
      ++cnt;
    ++i;
  }
  return cnt;
}

// Normalizes a bound of list.index(x, start[, end]) like a CPython slice bound:
// a negative one counts from the end, then it is clamped to [0, n].
static inline int64_t __ESBMC_list_search_bound(int64_t bound, int64_t n)
{
  if (bound < 0)
  {
    bound += n;
    if (bound < 0)
      bound = 0;
  }
  return bound > n ? n : bound;
}

size_t __ESBMC_list_index_range(
  const PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size,
  int64_t start,
  int64_t end)
{
  if (!l || !item)
    return 0;

  int64_t n = (int64_t)l->size;
  start = __ESBMC_list_search_bound(start, n);
  end = __ESBMC_list_search_bound(end, n);

  size_t i = (size_t)start;
  while (i < (size_t)end)
  {
    const PyObject *elem = &l->items[i];
    if (__ESBMC_item_equal(elem, item, item_type_id, item_size))
      return i;
    ++i;
  }
  // Not found in l[start:end]. Return the SIZE_MAX sentinel so the frontend can
  // raise a catchable ValueError (the dict KeyError / list.remove pattern);
  // asserting here would be an uncatchable property violation instead.
  return SIZE_MAX;
}

// Python compares numbers by value whatever their type, so 1, 1.0 and True
// match one another. An int or bool item is held as int64_t.
static inline bool __ESBMC_number_eq(
  const PyObject *elem,
  const void *item,
  bool item_is_float,
  size_t int_id,
  size_t float_id,
  size_t bool_id)
{
  const bool elem_is_float = elem->type_id == float_id;
  if (
    elem->size != 8 ||
    !(elem_is_float || elem->type_id == int_id || elem->type_id == bool_id))
    return false;
  if (item_is_float != elem_is_float)
    return __ESBMC_int_float_eq(
      *(const int64_t *)(item_is_float ? elem->value : item),
      *(const double *)(item_is_float ? item : elem->value));
  return item_is_float
           ? __ESBMC_float_is_or_eq(
               *(const double *)elem->value, *(const double *)item)
           : *(const int64_t *)elem->value == *(const int64_t *)item;
}

// The index in l[start:end] of the first element equal to an int, bool or float
// item, or SIZE_MAX.
size_t __ESBMC_list_find_number(
  const PyListObject *l,
  const void *item,
  bool item_is_float,
  size_t int_id,
  size_t float_id,
  size_t bool_id,
  int64_t start,
  int64_t end)
{
  if (!l || !item)
    return SIZE_MAX;

  int64_t n = (int64_t)l->size;
  start = __ESBMC_list_search_bound(start, n);
  end = __ESBMC_list_search_bound(end, n);

  size_t i = (size_t)start;
  while (i < (size_t)end)
  {
    if (
      __ESBMC_number_eq(
        &l->items[i], item, item_is_float, int_id, float_id, bool_id))
      return i;
    ++i;
  }
  return SIZE_MAX;
}

// `o in s` for an element o read from another set: 1, 1.0 and True are one
// element. One loop for both kinds, as o's type is often symbolic.
bool __ESBMC_set_contains_obj(
  const PyListObject *s,
  const PyObject *o,
  size_t int_id,
  size_t float_id,
  size_t bool_id)
{
  if (!s)
    return false;
  const bool is_float = o->type_id == float_id;
  const bool is_number =
    o->size == 8 && (is_float || o->type_id == int_id || o->type_id == bool_id);
  size_t i = 0;
  while (i < s->size)
  {
    const PyObject *e = &s->items[i];
    // A NULL value is None, stored with size 0.
    if (
      is_number
        ? __ESBMC_number_eq(e, o->value, is_float, int_id, float_id, bool_id)
        : e->type_id == o->type_id && e->size == o->size &&
            (!o->value || __ESBMC_values_equal(e->value, o->value, o->size)))
      return true;
    ++i;
  }
  return false;
}

// How many elements of l equal an int, bool or float item.
size_t __ESBMC_list_count_number(
  const PyListObject *l,
  const void *item,
  bool item_is_float,
  size_t int_id,
  size_t float_id,
  size_t bool_id)
{
  if (!l || !item)
    return 0;

  size_t cnt = 0;
  size_t i = 0;
  while (i < l->size)
  {
    if (
      __ESBMC_number_eq(
        &l->items[i], item, item_is_float, int_id, float_id, bool_id))
      ++cnt;
    ++i;
  }
  return cnt;
}

/* ---------- extend list ---------- */

// elem_size: the statically-known element byte width from the frontend, used
// as the copy length so __ESBMC_copy_value sees a compile-time constant and
// takes its branch-free fast path. Without it the length is the symbolic field
// read elem->size, which drops the copy into memcpy's per-byte loop and
// unwinds it once per element (__ESBMC_list_store_elem threads the same
// constant for the same reason, see above). 0 means the frontend could not
// supply a width and reproduces the previous behaviour exactly.
void __ESBMC_list_extend(
  PyListObject *l,
  const PyListObject *other,
  size_t elem_size)
{
  if (!l || !other)
    return;
  __ESBMC_list_may_nest_from(l, other);

  // other may be l itself, so its size is read first.
  const size_t n = other->size;
  size_t i = 0;
  while (i < n)
  {
    const PyObject *elem = &other->items[i];

    // Reuse the float-aware copier so the SMT model tracks size.
    size_t copy_size = (elem_size != 0) ? elem_size : elem->size;
    void *copied_value =
      __ESBMC_copy_value(elem->value, copy_size, elem->type_id, 0, NULL, 0);

    l->items[l->size].value = copied_value;
    l->items[l->size].float_idx = elem->float_idx;
    l->items[l->size].type_id = elem->type_id;
    l->items[l->size].size = elem->size;
    l->size++;

    ++i;
  }
}

// Extend variant for a source list of tagged scalars: their payload width is
// per-element and symbolic, so the elem_size above and __ESBMC_copy_value's
// o->size fallback both overrun (#7716). Reuses the bounded copy.
void __ESBMC_list_extend_tagged(
  PyListObject *l,
  const PyListObject *other,
  size_t float_type_id)
{
  if (!l || !other)
    return;

  const size_t n = other->size;
  size_t i = 0;
  while (i < n)
  {
    const PyObject *elem = &other->items[i];
    if (elem->size == 0)
    {
      l->items[l->size] = *elem;
      l->size++;
    }
    else
      __ESBMC_list_push_tagged(
        l, elem->value, elem->type_id, elem->size, float_type_id);
    ++i;
  }
}

void __ESBMC_list_clear(PyListObject *l)
{
  if (!l)
    return;
  l->size = 0;
}

size_t __ESBMC_list_find_index(
  PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  __ESBMC_assert(l != NULL, "KeyError: dictionary is null");
  __ESBMC_assert(item != NULL, "KeyError: key is null");
  __ESBMC_assert(l->size > 0, "KeyError: dictionary is empty");

  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];

    if (__ESBMC_item_equal(elem, item, item_type_id, item_size))
      return i;

    i = i + 1;
  }

  __ESBMC_assert(0, "KeyError: key not found in dictionary");
  return 0;
}

// Fast-equal for dict-key lookup. Adds 8-byte-aligned fast paths for tuple
// keys (sizes 16/24/32) on top of __ESBMC_values_equal's scalar paths.
// Kept local to list_try_find_index so that generic values_equal callers
// (list_eq, list_contains, etc.) are not penalised by extra branches.
static inline bool __ESBMC_key_equal(const void *a, const void *b, size_t size)
{
  if (a == b)
    return true;
  if (size == 8)
    return *(const int64_t *)a == *(const int64_t *)b;
  if (size == 1)
    return *(const uint8_t *)a == *(const uint8_t *)b;
  if (size == 16)
    return ((const int64_t *)a)[0] == ((const int64_t *)b)[0] &&
           ((const int64_t *)a)[1] == ((const int64_t *)b)[1];
  if (size == 24)
    return ((const int64_t *)a)[0] == ((const int64_t *)b)[0] &&
           ((const int64_t *)a)[1] == ((const int64_t *)b)[1] &&
           ((const int64_t *)a)[2] == ((const int64_t *)b)[2];
  if (size == 32)
    return ((const int64_t *)a)[0] == ((const int64_t *)b)[0] &&
           ((const int64_t *)a)[1] == ((const int64_t *)b)[1] &&
           ((const int64_t *)a)[2] == ((const int64_t *)b)[2] &&
           ((const int64_t *)a)[3] == ((const int64_t *)b)[3];
  return memcmp(a, b, size) == 0;
}

// Distinct tuples used as dict keys while stored as marked lists, as
// tuple(...) gives. A key is replaced by the pooled tuple equal to it, so the
// dict compares keys by pointer as it does any other.
#define __ESBMC_TUPLE_KEY_POOL 64
static const PyListObject *__ESBMC_tuple_key_pool[__ESBMC_TUPLE_KEY_POOL];
static size_t __ESBMC_tuple_key_count = 0;

// A key is hashable, so its items hold no list; a nested tuple compares by
// identity.
static inline bool
__ESBMC_tuple_key_equal(const PyListObject *a, const PyListObject *b)
{
  if (a->size != b->size)
    return false;
  size_t k = 0;
  while (k < a->size)
  {
    const PyObject *x = &a->items[k];
    const PyObject *y = &b->items[k];
    if (
      x->type_id != y->type_id || x->size != y->size ||
      !__ESBMC_key_equal(x->value, y->value, x->size))
      return false;
    ++k;
  }
  return true;
}

const PyListObject *__ESBMC_tuple_key_intern(const PyListObject *key)
{
  size_t i = 0;
  while (i < __ESBMC_tuple_key_count)
  {
    if (__ESBMC_tuple_key_equal(__ESBMC_tuple_key_pool[i], key))
      return __ESBMC_tuple_key_pool[i];
    ++i;
  }
  __ESBMC_assert(
    __ESBMC_tuple_key_count < __ESBMC_TUPLE_KEY_POOL,
    "too many distinct tuple() dict keys");
  __ESBMC_tuple_key_pool[__ESBMC_tuple_key_count++] = key;
  return key;
}

size_t __ESBMC_list_try_find_index(
  PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  if (!l || !item || l->size == 0)
    return SIZE_MAX;

  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];
    bool same_type = elem->type_id == item_type_id;
    if (__ESBMC_tuples_by_member)
    {
      const int equal =
        __ESBMC_tuple_equal(elem->value, elem->type_id, item, item_type_id);
      if (equal == 1)
        return i;
      same_type = equal == 3 || (same_type && equal == 2);
    }

    // The sizes are equal here; compare at whichever one symex knows, so
    // memcmp's byte loop stays bounded. A key that is a str on one path and
    // an int on another has a symbolic item_size (#10339); an element of a
    // nondet list has a symbolic stored size.
    if (same_type && elem->size == item_size)
    {
      size_t size = __builtin_constant_p(item_size) ? item_size : elem->size;
      if (
        item_type_id == __ESBMC_float_type_id
          ? __ESBMC_elem_equal(elem->value, item, item_type_id, size)
          : __ESBMC_key_equal(elem->value, item, size))
        return i;
    }

    i = i + 1;
  }

  return SIZE_MAX; // Not found
}

bool __ESBMC_list_remove_at(PyListObject *l, size_t index)
{
  __ESBMC_assert(l != NULL, "list_remove_at: list is null");
  __ESBMC_assert(
    index < l->size, "IndexError: list_remove_at: index out of bounds");

  // Shift elements to fill the gap
  size_t i = index;
  while (i < l->size - 1)
  {
    l->items[i] = l->items[i + 1];
    i++;
  }

  // Decrease size
  l->size = l->size - 1;
  return true;
}

PyObject *__ESBMC_list_pop(PyListObject *l, int64_t index)
{
  // An uncaught IndexError ends the program, so a failed check also ends the
  // path rather than reporting the reads past it.
  __ESBMC_assert(l != NULL, "IndexError: pop from empty list");
  __ESBMC_assume(l != NULL);
  __ESBMC_assert(l->size > 0, "IndexError: pop from empty list");
  __ESBMC_assume(l->size > 0);

  // Handle negative index or default (pop last element)
  size_t actual_index;
  if (index < 0)
  {
    // Convert negative index to positive
    int64_t positive_index = (int64_t)l->size + index;
    __ESBMC_assert(positive_index >= 0, "IndexError: pop index out of range");
    __ESBMC_assume(positive_index >= 0);
    actual_index = (size_t)positive_index;
  }
  else
    actual_index = (size_t)index;

  __ESBMC_assert(actual_index < l->size, "IndexError: pop index out of range");
  __ESBMC_assume(actual_index < l->size);

  // Make a copy of the element to return before shifting
  PyObject *popped = __ESBMC_alloca(sizeof(PyObject));

  // Return the removed object as-is. The payload already has stable storage
  // and shifting the remaining slots only moves PyObject descriptors.
  *popped = l->items[actual_index];

  // Now shift elements to fill the gap
  size_t i = actual_index;
  while (i < l->size - 1)
  {
    l->items[i] = l->items[i + 1];
    i++;
  }

  // Decrease size
  l->size = l->size - 1;

  return popped;
}

// Whether o is an int, bool or float, each held in 8 bytes.
static inline bool __ESBMC_is_number(
  const PyObject *o,
  size_t int_id,
  size_t float_id,
  size_t bool_id)
{
  return o->size == 8 && (o->type_id == int_id || o->type_id == float_id ||
                          o->type_id == bool_id);
}

bool __ESBMC_dict_eq(
  const PyListObject *lhs_keys,
  const PyListObject *lhs_values,
  const PyListObject *rhs_keys,
  const PyListObject *rhs_values,
  size_t int_type_id,
  size_t float_type_id,
  size_t bool_type_id,
  size_t list_type_id)
{
  if (!lhs_keys || !lhs_values || !rhs_keys || !rhs_values)
    return false;

  // Sizes must match
  if (lhs_keys->size != rhs_keys->size)
    return false;

  // For each key-value pair in lhs, check if it exists in rhs
  size_t i = 0;
  while (i < lhs_keys->size)
  {
    const PyObject *lhs_key = &lhs_keys->items[i];
    const PyObject *lhs_value = &lhs_values->items[i];

    // Find this key in rhs_keys
    size_t rhs_idx = __ESBMC_list_try_find_index(
      (PyListObject *)rhs_keys,
      lhs_key->value,
      lhs_key->type_id,
      lhs_key->size);

    // Key not found in rhs
    if (rhs_idx == SIZE_MAX)
      return false;

    // Key found: compare the corresponding values
    const PyObject *rhs_value = &rhs_values->items[rhs_idx];

    // None values are stored as (value=NULL, size=0).
    const bool lhs_is_none = (lhs_value->value == NULL && lhs_value->size == 0);
    const bool rhs_is_none = (rhs_value->value == NULL && rhs_value->size == 0);
    if (lhs_is_none || rhs_is_none)
    {
      if (lhs_is_none != rhs_is_none)
        return false;
    }
    // A list value is a pointer to its list, which differs between equal lists.
    else if (
      lhs_value->type_id == list_type_id && rhs_value->type_id == list_type_id)
    {
      if (!__ESBMC_list_eq(
            *(const PyListObject **)lhs_value->value,
            *(const PyListObject **)rhs_value->value,
            list_type_id,
            0,
            float_type_id,
            0))
        return false;
    }
    else if (
      lhs_value->type_id != rhs_value->type_id &&
      __ESBMC_is_number(rhs_value, int_type_id, float_type_id, bool_type_id))
    {
      // Python compares numbers by value (1 == 1.0 == True), but an int, a
      // float and a bool differ in type_id and a float also in its bits, so
      // the byte compare below would wrongly differ.
      if (!__ESBMC_number_eq(
            lhs_value,
            rhs_value->value,
            rhs_value->type_id == float_type_id,
            int_type_id,
            float_type_id,
            bool_type_id))
        return false;
    }
    else
    {
      // type_id alone does not pin size for variable-sized payloads
      // (e.g. strings: same type_id, size == strlen+1).
      if (!__ESBMC_item_equal(
            lhs_value, rhs_value->value, rhs_value->type_id, rhs_value->size))
        return false;
    }

    i++;
  }

  return true;
}

PyListObject *__ESBMC_list_copy(const PyListObject *l)
{
  if (!l)
    return NULL;

  // Create new list
  PyListObject *copied = __ESBMC_list_create();
  copied->may_nest = l->may_nest;

  // Copy all elements
  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];

    // Generic per-element copy: float_type_id=0 disables float-aware copy,
    // ptr_free=0 routes through memcpy (we don't track per-element types).
    void *copied_value =
      __ESBMC_copy_value(elem->value, elem->size, elem->type_id, 0, NULL, 0);

    // Add to new list
    copied->items[copied->size].value = copied_value;
    copied->items[copied->size].float_idx = elem->float_idx;
    copied->items[copied->size].type_id = elem->type_id;
    copied->items[copied->size].size = elem->size;
    copied->size++;

    ++i;
  }

  return copied;
}

// Shallow copy with __ESBMC_list_push_shallow's sharing rules: scalar
// elements get independent buffers, pointer-payload elements (nested
// lists/dicts/None) keep their pointer record — i.e. Python's shallow-copy
// semantics, unlike __ESBMC_list_copy whose generic byte-copy drops stored
// pointers (#5102). Used for tuple(list) and list slice self-assignment.
// elem_size: statically-known scalar element byte size (0 if unknown); passed
// through to the per-element copy so it can take the constant-size fast path
// instead of the symbolic o->size memcpy loop. 0 preserves prior behaviour.
// reversed(l): the items of l in reverse order, copied as
// __ESBMC_list_copy_shallow_sz copies them.
PyListObject *__ESBMC_list_reversed(
  PyListObject *l,
  size_t list_type_id,
  size_t elem_size,
  size_t float_type_id)
{
  __ESBMC_assert(l != NULL, "list_reversed: list is null");
  PyListObject *reversed = __ESBMC_list_create();
  size_t i = l->size;
  while (i > 0)
  {
    i--;
    __ESBMC_list_push_shallow_sz(
      reversed, &l->items[i], list_type_id, elem_size, float_type_id);
  }
  return reversed;
}

// The characters of a str s, each a one-character str: all bytes 0b10xxxxxx
// belong to the character that starts before them.
PyListObject *__ESBMC_list_of_str(const char *s, size_t str_type_id)
{
  __ESBMC_assert(s != NULL, "list_of_str: str is null");
  PyListObject *chars = __ESBMC_list_create();
  while (*s)
  {
    char c[5] = {0};
    size_t n = 0;
    do
      c[n++] = *s++;
    while (n < 4 && ((unsigned char)*s & 0xC0) == 0x80);
    __ESBMC_list_push(chars, c, str_type_id, n + 1, 0, 1);
  }
  return chars;
}

// reversed(s) for a str s: its characters, each a one-character str, in
// reverse order.
PyListObject *__ESBMC_list_reversed_str(const char *s, size_t str_type_id)
{
  __ESBMC_assert(s != NULL, "list_reversed_str: str is null");
  PyListObject *reversed = __ESBMC_list_create();
  size_t end = strlen(s);
  while (end > 0)
  {
    size_t i = end - 1;
    while (i > 0 && ((unsigned char)s[i] & 0xC0) == 0x80)
      i--;
    char c[5] = {0};
    for (size_t k = i; k < end && k < i + 4; k++)
      c[k - i] = s[k];
    __ESBMC_list_push(reversed, c, str_type_id, end - i + 1, 0, 1);
    end = i;
  }
  return reversed;
}

PyListObject *__ESBMC_list_copy_shallow_sz(
  PyListObject *l,
  size_t list_type_id,
  size_t elem_size,
  size_t float_type_id)
{
  __ESBMC_assert(l != NULL, "list_copy_shallow: list is null");
  PyListObject *copied = __ESBMC_list_create();
  size_t i = 0;
  while (i < l->size)
  {
    __ESBMC_list_push_shallow_sz(
      copied, &l->items[i], list_type_id, elem_size, float_type_id);
    i++;
  }
  return copied;
}

// tuple(x) of a list is modelled as a list copy marked as a tuple, so that
// isinstance can tell the two apart (#8777)
void __ESBMC_list_mark_tuple(PyListObject *l)
{
__ESBMC_HIDE:;
  l->is_tuple = true;
}

bool __ESBMC_list_is_tuple(const PyListObject *l)
{
__ESBMC_HIDE:;
  return l != NULL && l->is_tuple;
}

void __ESBMC_list_mark_set(PyListObject *l)
{
__ESBMC_HIDE:;
  l->type = &__ESBMC_set_type;
}

/* l is a copy of `from`, so it is a set if that one is. */
void __ESBMC_list_mark_like(PyListObject *l, const PyListObject *from)
{
__ESBMC_HIDE:;
  l->type = from->type;
}

bool __ESBMC_list_is_set(const PyListObject *l)
{
__ESBMC_HIDE:;
  return l != NULL && l->type == &__ESBMC_set_type;
}

// Store `o` into an existing slot, with __ESBMC_list_push_shallow's sharing
// rules: pointer-payload elements (nested lists/dicts/None, size == 0 or
// type_id == list_type_id) keep their pointer record; scalars get an
// independent byte-copy so two slots never alias one buffer.
// elem_size: the statically-known element byte size from the frontend (the
// list's declared element type). The deep-copy path uses it as the copy
// length so __ESBMC_copy_value sees a compile-time constant and takes its
// branch-free fast path, instead of the symbolic-index field read o->size
// (which forces memcpy's per-byte loop to unwind per element). Falls back to
// o->size when the frontend could not supply a concrete size (elem_size == 0).
static void __ESBMC_list_store_elem(
  PyObject *slot,
  const PyObject *o,
  size_t list_type_id,
  size_t elem_size)
{
  if (__ESBMC_list_elem_is_shared(o, list_type_id))
  {
    *slot = *o;
    return;
  }
  size_t copy_size = (elem_size != 0) ? elem_size : o->size;
  slot->value = __ESBMC_copy_value(o->value, copy_size, o->type_id, 0, NULL, 0);
  slot->float_idx = o->float_idx;
  slot->type_id = o->type_id;
  slot->size = o->size;
}

// CPython slice assignment: l[lower:upper:step] = src.
// has_lower/has_upper distinguish an absent bound from an explicit one;
// present bounds follow slice.indices(len(l)) normalization (negative bounds
// add len, then clamp). step == 1 may resize the list (replace [start, stop)
// with all of src); any other step requires len(src) == slice length, as in
// CPython, which raises ValueError otherwise (modelled as a failing assert,
// like the step-zero case).
bool __ESBMC_list_slice_assign(
  PyListObject *l,
  int64_t lower,
  int has_lower,
  int64_t upper,
  int has_upper,
  int64_t step,
  const PyListObject *src,
  size_t list_type_id,
  size_t elem_size)
{
  __ESBMC_assert(
    l != NULL && src != NULL, "list_slice_assign: list or source is null");
  __ESBMC_assert(step != 0, "ValueError: slice step cannot be zero");
  __ESBMC_list_may_nest_from(l, src);

  int64_t size = (int64_t)l->size;
  int64_t lo_clamp = (step < 0) ? -1 : 0;
  int64_t hi_clamp = (step < 0) ? size - 1 : size;

  int64_t start;
  if (has_lower)
  {
    start = (lower < 0) ? lower + size : lower;
    if (start < lo_clamp)
      start = lo_clamp;
    if (start > hi_clamp)
      start = hi_clamp;
  }
  else
    start = (step < 0) ? size - 1 : 0;

  int64_t stop;
  if (has_upper)
  {
    stop = (upper < 0) ? upper + size : upper;
    if (stop < lo_clamp)
      stop = lo_clamp;
    if (stop > hi_clamp)
      stop = hi_clamp;
  }
  else
    stop = (step < 0) ? -1 : size;

  int64_t slicelen;
  if (step < 0)
    slicelen = (stop < start) ? (start - stop - 1) / (-step) + 1 : 0;
  else
    slicelen = (start < stop) ? (stop - start - 1) / step + 1 : 0;

  int64_t srclen = (int64_t)src->size;

  // Self-assignment (l[1:] = l): snapshot src before mutating l, with the
  // same sharing rules as the writes below (see __ESBMC_list_copy_shallow_sz).
  // Pass elem_size so the snapshot's scalar copies take the constant-size fast
  // path too (the writes below already do via __ESBMC_list_store_elem).
  if (src == l)
    src = __ESBMC_list_copy_shallow_sz(l, list_type_id, elem_size, 0);

  if (step == 1)
  {
    if (srclen < slicelen)
    {
      // Shrink: shift the tail left to close the gap.
      int64_t to = start + srclen;
      int64_t from = start + slicelen;
      while (from < size)
        l->items[to++] = l->items[from++];
    }
    else if (srclen > slicelen)
    {
      // Grow: shift the tail right, last element first.
      int64_t shift = srclen - slicelen;
      int64_t i = size - 1;
      while (i >= start + slicelen)
      {
        l->items[i + shift] = l->items[i];
        i--;
      }
    }
    l->size = (size_t)(size + srclen - slicelen);
  }
  else
    __ESBMC_assert(
      srclen == slicelen,
      "ValueError: attempt to assign sequence of different size to extended "
      "slice");

  // For step != 1 a length mismatch has already failed the assert above;
  // still bound the writes by the slice so no slot outside it is touched.
  int64_t writelen = srclen;
  if (step != 1 && slicelen < writelen)
    writelen = slicelen;

  int64_t k = 0;
  int64_t idx = start;
  while (k < writelen)
  {
    __ESBMC_list_store_elem(
      &l->items[idx], &src->items[k], list_type_id, elem_size);
    idx += step;
    k++;
  }

  return true;
}

/* Find the first element equal to item and shift the tail left over it.
 * Search and shift are kept in separate loops: nesting them makes symex
 * emit one full shift per candidate index, which is quadratic in the list
 * length (see #7361). */
static bool __ESBMC_list_remove_first(
  PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  size_t i = 0;
  while (i < l->size)
  {
    const PyObject *elem = &l->items[i];
    if (__ESBMC_item_equal(elem, item, item_type_id, item_size))
      break;
    i++;
  }

  if (i == l->size)
    return false;

  size_t j = i;
  while (j < l->size - 1)
  {
    l->items[j] = l->items[j + 1];
    j++;
  }
  l->size--;
  return true;
}

bool __ESBMC_list_remove(
  PyListObject *l,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  __ESBMC_assert(l != NULL, "ValueError: list is null");

  return __ESBMC_list_remove_first(l, item, item_type_id, item_size);
}

/* set.add(elem) — append elem to the underlying list iff it is not
 * already present. Returns true when the set was modified. */
bool __ESBMC_set_add(
  PyListObject *s,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  __ESBMC_assert(s != NULL, "ValueError: set is null");

  if (__ESBMC_list_contains(s, item, item_type_id, item_size))
    return false;

  // A float gets its own __ESBMC_float_buf entry, which a read goes through.
  return __ESBMC_list_push(
    s, item, item_type_id, item_size, __ESBMC_float_type_id, 0);
}

/* set.discard(elem) — like list.remove but silent when the element is
 * absent. Returns true when an element was removed. */
bool __ESBMC_set_discard(
  PyListObject *s,
  const void *item,
  size_t item_type_id,
  size_t item_size)
{
  __ESBMC_assert(s != NULL, "ValueError: set is null");

  return __ESBMC_list_remove_first(s, item, item_type_id, item_size);
}

bool __ESBMC_list_lt(
  const PyListObject *l1,
  const PyListObject *l2,
  int type_flag,
  size_t float_type_id);

// type_flag is that of __ESBMC_list_lt, or 4 plus the flag of the inner
// lists for a list of lists, which compare as __ESBMC_list_lt does.
void __ESBMC_list_sort(PyListObject *l, int type_flag, uint64_t float_type_id)
{
  if (!l || l->size <= 1)
    return;

  size_t n = l->size;

  size_t i = 1;
  while (i < n)
  {
    PyObject tmp = l->items[i];
    size_t j = i;

    while (j > 0)
    {
      PyObject *prev = &l->items[j - 1];

      // For numeric types both sizes must match (same storage width).
      // For strings sizes may differ ("apple"=6 vs "banana"=7), so only
      // reject mismatched sizes for non-string (non-type_flag-2) lists.
      if (prev->size != tmp.size && type_flag != 2)
        break;

      bool prev_greater = false;

      // Dispatch on type_flag, not on prev->size. type_flag is a literal from
      // the frontend, so symex decides it and never enters the arm it did not
      // select; prev->size is a field read through the element array, which
      // does not fold, so leading with it made every numeric comparison also
      // symex the memcmp below and unwind its byte loop to --unwind (#7361's
      // defect class, docs/roadmap/symex-dead-work-cost-plan.md §3).
      if (type_flag >= 4)
        prev_greater = __ESBMC_list_lt(
          *(const PyListObject **)tmp.value,
          *(const PyListObject **)prev->value,
          type_flag - 4,
          float_type_id);
      else if (type_flag != 2)
      {
        // Numeric list: no lexicographic arm. The frontend widens every
        // numeric element to 8 bytes (bools arrive as bool_as_long), so the
        // size-1 arm below is currently unreachable and kept only because
        // removing it is a separate change; a byte compare of two numbers
        // would be wrong anyway, which is why the memcmp arm is gone.
        if (prev->size == 8)
        {
          if (type_flag == 0)
          {
            // All-integer list: compare as int64_t.
            // Stays entirely in integer arithmetic — fast for the SMT solver.
            int64_t a = *(const int64_t *)prev->value;
            int64_t b = *(const int64_t *)tmp.value;
            prev_greater = (a > b);
          }
          else if (type_flag == 1)
          {
            // All-float list: read bits directly as IEEE 754 double.
            double a = *(const double *)prev->value;
            double b = *(const double *)tmp.value;
            prev_greater = (a > b);
          }
          else if (type_flag == 3)
          {
            // Mixed int + float list.
            // Per-element dispatch: check each element's own type_id.
            //   float element → read bits as double
            //   int element   → numeric cast (double)(int64_t) [exact to 2^53]
            double a = (prev->type_id == float_type_id)
                         ? (*(const double *)prev->value)
                         : ((double)(*(const int64_t *)prev->value));
            double b = (tmp.type_id == float_type_id)
                         ? (*(const double *)tmp.value)
                         : ((double)(*(const int64_t *)tmp.value));
            prev_greater = (a > b);
          }
        }
        else if (prev->size == 1)
        {
          // bool / single-byte
          uint8_t a = *(const uint8_t *)prev->value;
          uint8_t b = *(const uint8_t *)tmp.value;
          prev_greater = (a > b);
        }
      }
      else if (prev->size == 1)
      {
        // The empty string, whose only byte is the terminator. Kept ahead of
        // the memcmp arm so this reads exactly as it did before the dispatch
        // was reordered.
        uint8_t a = *(const uint8_t *)prev->value;
        uint8_t b = *(const uint8_t *)tmp.value;
        prev_greater = (a > b);
      }
      else
      {
        // String / lexicographic comparison.
        //
        // Must use min(prev->size, tmp->size) as the memcmp length.
        // Using prev->size alone reads past the end of tmp's buffer when
        // prev is longer than tmp — ESBMC models that out-of-bounds byte as
        // a symbolic value, making the comparison nondeterministic.
        //
        // After the shared prefix compares equal, the shorter string is
        // lesser (matching Python / C string ordering).
        size_t min_size = (prev->size < tmp.size) ? prev->size : tmp.size;
        int cmp = memcmp(prev->value, tmp.value, min_size);
        if (cmp == 0)
          cmp = (prev->size > tmp.size) - (prev->size < tmp.size);
        prev_greater = (cmp > 0);
      }

      if (!prev_greater)
        break;

      l->items[j] = l->items[j - 1];
      j--;
    }

    l->items[j] = tmp;
    i++;
  }
}

// Python's a < b on two tuples of one type, n_items items each, every item an
// int64 or a double (bit k of float_items set for a double): the first pair of
// items that differ decides. Members compare as CPython's `is or ==`, as in
// __ESBMC_list_lt.
static bool __ESBMC_tuple_lt(
  const PyObject *a,
  const PyObject *b,
  size_t n_items,
  uint64_t float_items)
{
  size_t k = 0;
  while (k < n_items)
  {
    if ((float_items >> k) & 1)
    {
      double x = ((const double *)a->value)[k];
      double y = ((const double *)b->value)[k];
      if (!__ESBMC_float_is_or_eq(x, y))
        return x < y;
    }
    else
    {
      int64_t x = ((const int64_t *)a->value)[k];
      int64_t y = ((const int64_t *)b->value)[k];
      if (x != y)
        return x < y;
    }
    k++;
  }
  return false;
}

// list.sort() over tuples of one type, as described for __ESBMC_tuple_lt. An
// insertion sort that moves an element only past a strictly greater one (a
// strictly smaller one under reverse) is stable both ways, as CPython's is.
void __ESBMC_list_sort_tuples(
  PyListObject *l,
  size_t n_items,
  uint64_t float_items,
  bool reverse)
{
  if (!l || l->size <= 1)
    return;

  size_t n = l->size;
  size_t i = 1;
  while (i < n)
  {
    PyObject tmp = l->items[i];
    size_t j = i;
    while (j > 0)
    {
      const PyObject *prev = &l->items[j - 1];
      bool before = reverse
                      ? __ESBMC_tuple_lt(prev, &tmp, n_items, float_items)
                      : __ESBMC_tuple_lt(&tmp, prev, n_items, float_items);
      if (!before)
        break;
      l->items[j] = l->items[j - 1];
      j--;
    }
    l->items[j] = tmp;
    i++;
  }
}

// Lexicographic less-than for Python lists.
// type_flag:  0=int  1=float  2=str  3=mixed-int+float  (same encoding as
//             __ESBMC_list_sort)
// float_type_id: type_id hash for float elements (used when type_flag == 3)
//
// Returns true iff l1 < l2 under Python lexicographic ordering:
//   1. Compare element by element; the first unequal pair decides.
//   2. If all shared elements are equal, the shorter list is smaller.
bool __ESBMC_list_lt(
  const PyListObject *l1,
  const PyListObject *l2,
  int type_flag,
  size_t float_type_id)
{
  if (!l1 || !l2)
    return false;

  size_t n = l1->size < l2->size ? l1->size : l2->size;
  size_t i = 0;
  while (i < n)
  {
    const PyObject *a = &l1->items[i];
    const PyObject *b = &l2->items[i];
    i++;

    // Same pointer → elements are identical
    if (a->value == b->value)
      continue;

    if (type_flag == 2)
    {
      // String / lexicographic comparison.  a->size / b->size include the
      // null terminator (matching __ESBMC_list_sort convention).  Using
      // min_size (which includes the null byte of the shorter string) in
      // memcmp is safe: when two strings have the same content up to that
      // length, the null byte in the shorter string compares as 0 < any
      // real character, giving the correct "shorter < longer" result.
      size_t min_size = a->size < b->size ? a->size : b->size;
      int cmp = memcmp(a->value, b->value, min_size);
      if (cmp != 0)
        return cmp < 0;
      if (a->size != b->size)
        return a->size < b->size;
      // Strings are equal; continue to next element.
    }
    else if (a->size == 8 && type_flag == 1)
    {
      double av = *(const double *)a->value;
      double bv = *(const double *)b->value;
      if (!__ESBMC_float_is_or_eq(av, bv))
        return av < bv;
    }
    else if (a->size == 8 && type_flag == 3)
    {
      double av = (a->type_id == float_type_id)
                    ? *(const double *)a->value
                    : (double)(*(const int64_t *)a->value);
      double bv = (b->type_id == float_type_id) ? *(const double *)b->value
                  : (b->size == 1) ? (double)(*(const uint8_t *)b->value)
                                   : (double)(*(const int64_t *)b->value);
      if (!__ESBMC_float_is_or_eq(av, bv))
        return av < bv;
    }
    else if (a->size == 8)
    {
      // Integer (type_flag == 0)
      int64_t av = *(const int64_t *)a->value;
      int64_t bv = *(const int64_t *)b->value;
      if (av != bv)
        return av < bv;
    }
    else if (a->size == 1)
    {
      uint8_t av = *(const uint8_t *)a->value;
      uint8_t bv = *(const uint8_t *)b->value;
      if (av != bv)
        return av < bv;
    }
    else
    {
      // Fallback: byte-wise comparison (handles unusual sizes)
      size_t min_size = a->size < b->size ? a->size : b->size;
      int cmp = memcmp(a->value, b->value, min_size);
      if (cmp != 0)
        return cmp < 0;
      if (a->size != b->size)
        return a->size < b->size;
    }
  }

  // All shared elements equal: shorter list is less.
  return l1->size < l2->size;
}

void __ESBMC_list_reverse(PyListObject *l)
{
  if (!l || l->size <= 1)
    return;

  size_t left = 0;
  size_t right = l->size - 1;

  while (left < right)
  {
    /* Swap items[left] and items[right] in place */
    PyObject tmp = l->items[left];
    l->items[left] = l->items[right];
    l->items[right] = tmp;

    left++;
    right--;
  }
}

// In-place reverse of the sub-range l[lower:upper] (step 1). Lowers the idiom
// `l[lower:upper] = reversed(l[lower:upper])` to a single swap pass, avoiding
// the three heap passes the literal form generates (slice-read copy,
// reversed() rebuild, slice-assign resize+copy). Bounds are normalized exactly
// as CPython's slice.indices for step 1 — the same clamping
// __ESBMC_list_slice_assign uses — so the observable result is identical to the
// three-step form. has_lower/has_upper distinguish an absent bound (None) from
// an explicit one; the slice length equals itself, so no resize is needed.
void __ESBMC_list_reverse_range(
  PyListObject *l,
  int64_t lower,
  int has_lower,
  int64_t upper,
  int has_upper)
{
  __ESBMC_assert(l != NULL, "list_reverse_range: list is null");

  int64_t size = (int64_t)l->size;

  int64_t start;
  if (has_lower)
  {
    start = (lower < 0) ? lower + size : lower;
    if (start < 0)
      start = 0;
    if (start > size)
      start = size;
  }
  else
    start = 0;

  int64_t stop;
  if (has_upper)
  {
    stop = (upper < 0) ? upper + size : upper;
    if (stop < 0)
      stop = 0;
    if (stop > size)
      stop = size;
  }
  else
    stop = size;

  int64_t left = start;
  int64_t right = stop - 1;
  while (left < right)
  {
    PyObject tmp = l->items[left];
    l->items[left] = l->items[right];
    l->items[right] = tmp;
    left++;
    right--;
  }
}
