#ifndef IREP2_H_
#define IREP2_H_

/** @file irep2.h
 *  Classes and definitions for non-stringy internal representation.
 *
 *  Threading contract: irep2 nodes (type2t, expr2t) are built and rewritten
 *  by one thread at a time. Publish a tree to other threads only once mutation
 *  is complete, and only for reading.
 *
 *  Every node carries an intrusive atomic refcount (irep2t::refcount), managed
 *  by irep_container. Two containers holding the same node can therefore be
 *  dropped from different threads safely, but the *pointee's* state is not
 *  protected: only one thread at a time may obtain a mutable view (the
 *  non-const irep_container::get() / operator-> / operator*, which detach if
 *  refcount > 1).
 *
 *  The CRC cache (irep2t::crc_val) is a std::atomic<size_t> with 0 meaning
 *  "not yet computed". Producers compute on a local and release-store the
 *  result, so concurrent acquire-loads see either 0 (and recompute the same
 *  value) or the final value.
 */

#include <big-int/bigint.hh>
#include <util/base/threads.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <util/base/compiler_defs.h>
#include <util/irep/irep_idt.h>
#include <util/irep/irep.h>

// The list of irep2 expression kinds lives in expr_kinds.inc; the
// list of type kinds lives in type_kinds.inc. Every consumer (the
// enum entries, the per-kind forward declarations, the is/to/try_to
// predicate generators, the pretty name tables) #include the matching
// .inc with a redefining IREP2_EXPR / IREP2_TYPE macro.

namespace esbmct
{
/** Type-erased, non-owning callable reference: two pointers wide, no heap
 *  allocation. It must not outlive the callable it was constructed from.
 *
 *  Only the R(Args...) specialisation is defined, as for std::function.
 */
template <typename Signature>
class function_ref;

template <typename R, typename... Args>
class function_ref<R(Args...)>
{
public:
  template <
    typename F,
    typename = std::enable_if_t<
      !std::is_same_v<std::decay_t<F>, function_ref> &&
      std::is_invocable_r_v<R, F &, Args...>>>
  function_ref(F &&fn) noexcept
    : invoke_(&function_ref::call<std::remove_reference_t<F>>),
      ctx_(const_cast<void *>(static_cast<const void *>(std::addressof(fn))))
  {
  }

  R operator()(Args... args) const
  {
    if constexpr (std::is_void_v<R>)
      invoke_(ctx_, std::forward<Args>(args)...);
    else
      return invoke_(ctx_, std::forward<Args>(args)...);
  }

private:
  template <typename F>
  static R call(void *p, Args... args)
  {
    if constexpr (std::is_void_v<R>)
      (*static_cast<F *>(p))(std::forward<Args>(args)...);
    else
      return (*static_cast<F *>(p))(std::forward<Args>(args)...);
  }

  R (*invoke_)(void *, Args...);
  void *ctx_;
};

/** Mix a value into a running hash seed, using std::hash and the usual
 *  golden-ratio constant and shifts. The standard library has no
 *  std::hash_combine.
 */
template <class T>
inline void hash_combine(std::size_t &seed, const T &v)
{
  seed ^= std::hash<T>{}(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}
} // namespace esbmct

class type2t;
class expr2t;

/** Reference counted container for irep2 nodes.
 *
 *  Holds a raw `T *` and manages the node's intrusive refcount; the node is
 *  deleted when the count reaches zero. One allocation per node, with no
 *  separate control block.
 *
 *  Copy-on-write: a non-const `T *` / `T &` is available only through the
 *  non-const `get()` / `operator*` / `operator->`, which call `detach()`
 *  first. If the node is shared (refcount > 1), `detach()` rebinds this
 *  container to a fresh `T::clone()` and the other holders keep the original.
 *  This preserves the value semantics of the legacy `irept` while keeping most
 *  subtree copies cheap.
 *
 *  The refcount is atomic (release on decrement, relaxed on copy), but the
 *  container does not support concurrent mutation: see the threading contract
 *  at the top of this file.
 */
template <class T>
class irep_container
{
private:
  // Gate for the raw-pointer adopting constructor: only `make_irep` and other
  // friends can construct a tag, so user code cannot write
  // `expr2tc(new foo2t(...))` and must use the `foo2tc(...)` factories.
  struct make_tag
  {
    explicit make_tag() = default;
  };

  // Adopt a freshly-allocated node. The pointee's refcount must be 0
  // (i.e. just-new'd); we bump it to 1.
  irep_container(T *raw, make_tag) noexcept : ptr_(raw)
  {
    if (ptr_)
      counter_add(ptr_->refcount, 1u, std::memory_order_relaxed);
  }

  template <class U, class... Args>
  friend irep_container<typename U::base_type> make_irep(Args &&...args);

public:
  // Default: empty container, nullptr inside. `noexcept`/`constexpr` to
  // preserve the storage-class properties of the previous design.
  constexpr irep_container() noexcept : ptr_(nullptr)
  {
  }

  irep_container(const irep_container &ref) noexcept : ptr_(ref.ptr_)
  {
    if (ptr_)
      counter_add(ptr_->refcount, 1u, std::memory_order_relaxed);
  }

  irep_container(irep_container &&ref) noexcept : ptr_(ref.ptr_)
  {
    ref.ptr_ = nullptr;
  }

  ~irep_container()
  {
    release();
  }

  irep_container &operator=(const irep_container &ref) noexcept
  {
    if (this != &ref)
    {
      // Snapshot ref.ptr_ before release(): ref may be a member of an object
      // that release() destroys (e.g. `x = to_array_type(x).subtype` where x
      // holds the only reference to the array), and reading it afterwards is
      // use-after-free. This did crash with AppleClang, which reloads
      // ref.ptr_; gcc happened to cache it.
      T *new_ptr = ref.ptr_;
      if (new_ptr)
        counter_add(new_ptr->refcount, 1u, std::memory_order_relaxed);
      release();
      ptr_ = new_ptr;
    }
    return *this;
  }

  irep_container &operator=(irep_container &&ref) noexcept
  {
    if (this != &ref)
    {
      // Same use-after-free concern as the copy-assign path: snapshot
      // and null out ref before release(), so even if release() ends
      // up destroying the storage backing ref we never re-read it.
      T *new_ptr = ref.ptr_;
      ref.ptr_ = nullptr;
      release();
      ptr_ = new_ptr;
    }
    return *this;
  }

  // Const accessors: hand out the pointee without detaching, since
  // they're const operations. Prefer these whenever you only need to
  // read the node — they are O(1) atomic-free pointer loads.
  [[nodiscard]] const T &operator*() const noexcept
  {
    return *ptr_;
  }

  [[nodiscard]] const T *operator->() const noexcept
  {
    return ptr_;
  }

  [[nodiscard]] const T *get() const noexcept
  {
    return ptr_;
  }

  // Non-const accessors detach: a shared pointee (refcount > 1) is cloned and
  // rebound, and the CRC cache of the now uniquely-owned node is invalidated.
  // **WARNING:** the clone happens even if no mutation follows, so use the
  // const overloads above when a read is enough.
  T *get()
  {
    if (!ptr_)
      return nullptr;
    detach();
    // Single-writer contract: relaxed is enough to invalidate the
    // cache; the next crc() recomputation will publish via release.
    ptr_->crc_val.store(0, std::memory_order_relaxed);
#ifndef NDEBUG
    // Stamp the current thread as the writer of this (now uniquely
    // owned) node; if another thread is already inside a mutable
    // access on the same node, mark_writer asserts.
    ptr_->mark_writer();
#endif
    return ptr_;
  }

  T &operator*()
  {
    return *get();
  }

  T *operator->()
  {
    return get();
  }

  explicit operator bool() const noexcept
  {
    return ptr_ != nullptr;
  }

  void reset() noexcept
  {
    release();
    ptr_ = nullptr;
  }

  void detach()
  {
    if (!ptr_)
      return;
    // Acquire so we observe whatever state the owner of the prior
    // (about-to-be-replaced) reference flushed before storing here.
    // Almost always 1 — only shared subtrees go down the clone path.
    if (ptr_->refcount.load(std::memory_order_acquire) == 1)
      return;
    // Shared: clone into a fresh refcount-0 node and adopt it.
    *this = ptr_->clone();
  }

  friend void swap(irep_container &a, irep_container &b) noexcept
  {
    T *tmp = a.ptr_;
    a.ptr_ = b.ptr_;
    b.ptr_ = tmp;
  }

  void swap(irep_container &b) noexcept
  {
    using std::swap;
    swap(*this, b);
  }

  irep_container simplify() const
  {
    const T *foo = get();
    return foo->simplify();
  }

  size_t crc() const
  {
    const T *foo = get();
    // Acquire ordering on the load so a non-zero cached value also
    // synchronises with the writer that produced it (crc()'s release
    // store), and we observe whatever node state went into computing it.
    if (
      size_t cached = foo->crc_val.load(std::memory_order_acquire); cached != 0)
      return cached;
    return foo->crc();
  }

  /* Inline friends, so that these operators are found only when an operand is
   * (or derives from) this class: unrelated types get no implicit conversions
   * and shorter error messages.
   *
   * Assumes that T is totally ordered.
   *
   * TODO: when switching to >= C++20, replace these with only operator== and
   * operator<=>
   */

  friend bool operator==(const irep_container &a, const irep_container &b)
  {
    if (same(a, b))
      return true;

    if (!a || !b)
      return false;

    return *a == *b; // different pointees could still compare equal
  }

  friend bool operator!=(const irep_container &a, const irep_container &b)
  {
    return !(a == b);
  }

  friend bool operator<(const irep_container &a, const irep_container &b)
  {
    if (!b)
      return false; // If b is nil, nothing can be lower
    if (!a)
      return true; // nil is lower than non-nil

    if (same(a, b))
      return false;

    return *a < *b;
  }

  friend bool operator<=(const irep_container &a, const irep_container &b)
  {
    return !(a > b);
  }

  friend bool operator>=(const irep_container &a, const irep_container &b)
  {
    return !(a < b);
  }

  friend bool operator>(const irep_container &a, const irep_container &b)
  {
    return b < a;
  }

private:
  static bool same(const irep_container &a, const irep_container &b) noexcept
  {
    // Direct pointer equality is fine here because both pointers were
    // obtained from `new` (or are nullptr), so they are valid objects
    // of the same type and the comparison is well-defined.
    return a.ptr_ == b.ptr_;
  }

  // Drop our reference. Release ordering pairs with the acquire in
  // detach()/destruction on whichever container observes refcount==1
  // and is about to mutate or delete the pointee; this makes any
  // prior writes through *this happen-before that observer's access.
  void release() noexcept
  {
    if (!ptr_)
      return;
    unsigned int prev =
      counter_sub(ptr_->refcount, 1u, std::memory_order_release);
    if (prev == 1)
    {
      // Acquire fence prevents the delete (and any side-effects of
      // the destructor) from being reordered before the final
      // fetch_sub, ensuring we see the prior owner's writes.
      std::atomic_thread_fence(std::memory_order_acquire);
      delete ptr_;
    }
#ifndef NDEBUG
    else if (prev == 2)
    {
      // One owner remains and may now mutate the node. Clear the writer stamp;
      // its next non-const get() stamps it again.
      ptr_->clear_writer();
    }
#endif
  }

  T *ptr_;
};

typedef irep_container<type2t> type2tc;
typedef irep_container<expr2t> expr2tc;

/** Allocate an irep2 node and adopt it into an `irep_container`. This is the
 *  only place that should call `new` on a node.
 *
 *  `T` must derive from an irep2 base (`type2t` / `expr2t`) that exposes
 *  `base_type`; the result is an `irep_container<T::base_type>` (i.e.
 *  `type2tc` or `expr2tc`). Nothing leaks if a constructor throws.
 */
template <class T, class... Args>
inline irep_container<typename T::base_type> make_irep(Args &&...args)
{
  using container_t = irep_container<typename T::base_type>;
  return container_t(
    new T(std::forward<Args>(args)...), typename container_t::make_tag{});
}

typedef std::pair<std::string, std::string> member_entryt;
typedef std::list<member_entryt> list_of_memberst;

/** Base class for every irep2 node. Carries the intrusive refcount used by
 *  irep_container; see the threading contract at the top of this file.
 */
class irep2t
{
public:
  irep2t() noexcept
    : refcount(0)
#ifndef NDEBUG
      ,
      writer_thread(0)
#endif
  {
  }
  // Do NOT copy the refcount: no container has adopted the copy yet. clone()
  // wraps its result in an irep_container straight away.
  irep2t(const irep2t &) noexcept
    : refcount(0)
#ifndef NDEBUG
      ,
      writer_thread(0)
#endif
  {
  }
  // Refcount is per-object identity; assignment is meaningless on the
  // base. Subclasses' copy-assignment operators do not call into here.
  irep2t &operator=(const irep2t &) = delete;
  virtual ~irep2t() = default;

  mutable std::atomic<unsigned int> refcount;

#ifndef NDEBUG
  // Debug-only check of the single-writer contract. The first mutable access
  // through an irep_container stamps this slot with a hash of the thread id
  // (0 means "no writer"); a later mutable access from another thread is a
  // violation. release() clears the stamp when the refcount drops back to 1,
  // so handing a node over to a new sole owner on another thread is allowed.
  // A uintptr_t, unlike std::thread::id, makes the atomic lock-free on every
  // platform we target.
  mutable std::atomic<std::uintptr_t> writer_thread;

  static std::uintptr_t current_thread_tag() noexcept
  {
    auto h = std::hash<std::thread::id>{}(std::this_thread::get_id());
    // 0 is the "no writer" sentinel; if the hash collides with 0
    // (vanishingly unlikely but possible), bump it.
    return h == 0 ? 1 : static_cast<std::uintptr_t>(h);
  }

  void mark_writer() const noexcept
  {
    std::uintptr_t me = current_thread_tag();
    std::uintptr_t prev = writer_thread.load(std::memory_order_acquire);
    if (prev == me)
      return; // already mine, common fast path
    if (prev == 0)
    {
      // Race-free attempt to claim the slot. If we lose the CAS to a
      // concurrent writer we fall through to the mismatch assert
      // below, which is the contract violation.
      if (
        writer_thread.compare_exchange_strong(
          prev, me, std::memory_order_release, std::memory_order_acquire))
        return;
    }
    assert(
      prev == me &&
      "irep2 single-writer contract violated: a second thread tried to "
      "mutate a node already being mutated by another thread");
  }

  void clear_writer() const noexcept
  {
    writer_thread.store(0, std::memory_order_release);
  }
#endif
};

/** Base class for all types.
 *  Contains only a type identifier enumeration - for some types (such as bool,
 *  or empty,) there's no need for any significant amount of data to be stored.
 */
class type2t : public irep2t
{
public:
  /** Enumeration identifying each sort of type. Driven by
   *  type_kinds.inc; see that file's header for the IREP2_TYPE(kind,
   *  pretty_name) contract. */
  enum type_ids
  {
#define IREP2_TYPE(kind, pretty) kind##_id,
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
    end_type_id
  };

  /** Symbolic type exception class.
   *  To be thrown when attempting to fetch the width of a symbolic type, such
   *  as empty or code. Caller will have to worry about what to do about that.
   */
  class symbolic_type_excp
  {
  public:
    const char *what() const noexcept
    {
      return "symbolic type encountered";
    }
  };

  // Non-owning callable references: no allocation, unlike std::function.
  typedef esbmct::function_ref<void(const type2tc &)> const_subtype_delegate;
  typedef esbmct::function_ref<void(type2tc &)> subtype_delegate;

protected:
  /** Primary constructor.
   *  @param id Type ID of type being constructed
   */
  type2t(type_ids id);

  /** Copy constructor */
  type2t(const type2t &ref);

  void foreach_subtype_impl_const(const_subtype_delegate &t) const;
  void foreach_subtype_impl(subtype_delegate &t);

public:
  // Provide base / container types for some templates stuck on top:
  typedef type2tc container_type;
  typedef type2t base_type;

  virtual ~type2t() = default;

  /** Fetch the width of this type's bit representation. This is _not_ the
   *  same as its width in the ANSI-C byte model.
   *
   *  @throws symbolic_type_excp
   *  @throws array_type2t::inf_sized_array_excp
   *  @throws array_type2t::dyn_sized_array_excp
   *  @return Width in bits
   */
  unsigned int get_width() const;

  bool operator==(const type2t &ref) const;
  bool operator!=(const type2t &ref) const;
  bool operator<(const type2t &ref) const;

  /** Produce a human-readable string representation of type.
   *  @param indent Number of spaces to indent lines by in the output
   *  @return String obj containing representation of this object
   */
  std::string pretty(unsigned int indent = 0) const;

  /** Print the output of pretty() to stdout, for debugging and gdb.
   *  @see pretty
   */
  DUMP_METHOD void dump() const;

  /** Hash of this type, for use in hash containers. No longer a crc32,
   *  despite the name.
   *  @return Digest of the current type.
   */
  size_t crc() const;

  /** Structural comparison. Switch-dispatches on type_id and walks the
   *  kind's K::fields; returns false immediately when the type_ids differ.
   *  @param ref Reference to type to compare against
   *  @return True if types match, false otherwise
   */
  bool cmp(const type2t &ref) const;

  /** Trinary structural ordering. Mirrors `cmp` but returns -1/0/+1;
   *  mismatched type_ids are ordered by the id itself.
   *  @param ref Reference to type to measure against
   *  @return 0 if types are the same, 1 if this > ref, -1 if ref > this.
   */
  int lt(const type2t &ref) const;

  /** Extract a list of members from type as strings.
   *  Produces a list of pairs, mapping a member name to a string value. Used
   *  in the body of the pretty method.
   *  @see pretty
   *  @param indent Number of spaces to indent output strings with, if multiline
   *  @return list of name:value pairs.
   */
  list_of_memberst tostring(unsigned int indent) const;

  /** Clone method. Self explanatory.
   *  @return New container, containing a duplicate of this object.
   */
  type2tc clone() const;

  // Please see the equivalent methods in expr2t for documentation
  template <typename T>
  void foreach_subtype(T &&t) const
  {
    const_subtype_delegate wrapped(t);
    foreach_subtype_impl_const(wrapped);
  }

  template <typename T>
  void Foreach_subtype(T &&t)
  {
    subtype_delegate wrapped(t);
    foreach_subtype_impl(wrapped);
  }

  /** Instance of type_ids recording this types type. */
  const type_ids type_id;

  // CRC cache: 0 means "not yet computed". Atomic so that concurrent readers
  // never see a torn value; see the threading contract at the top of this
  // file.
  mutable std::atomic<size_t> crc_val;
};

/** Fetch identifying name for a type.
 *  @param type Type to fetch identifier for
 *  @return String containing name of type class.
 */
std::string get_type_id(const type2t &type);

/** Fetch identifying name for a type.
 *  Just passes through to type2t accepting function with the same name.
 *  @param type Type to fetch identifier for
 *  @return String containing name of type class.
 */
static inline std::string get_type_id(const type2tc &type)
{
  return get_type_id(*type);
}

/** Base class for all expressions.
 *  In this base, contains an expression id used for distinguishing different
 *  classes of expr, in addition we have a type as all exprs should have types.
 */
class expr2t : public irep2t
{
public:
  /** Enumeration identifying each sort of expr.
   */
  enum expr_ids
  {
// The single source of truth for the kind list lives in
// expr_kinds.inc; see that file's header for the IREP2_EXPR(kind,
// pretty_name) contract.
#define IREP2_EXPR(kind, pretty) kind##_id,
#include <irep2/expr_kinds.inc>
#undef IREP2_EXPR
    end_expr_id
  };

  // Non-owning callable references; see commentary on type2t's variants.
  typedef esbmct::function_ref<void(const expr2tc &)> const_op_delegate;
  typedef esbmct::function_ref<void(expr2tc &)> op_delegate;

protected:
  /** Primary constructor.
   *  @param type Type of this new expr
   *  @param id Class identifier for this new expr
   */
  expr2t(const type2tc &type, expr_ids id);
  /** Copy constructor */
  expr2t(const expr2t &ref);

  void foreach_operand_impl_const(const_op_delegate &expr) const;
  void foreach_operand_impl(op_delegate &expr);

public:
  // Provide base / container types for some templates stuck on top:
  typedef expr2tc container_type;
  typedef expr2t base_type;

  virtual ~expr2t() = default;

  expr2tc clone() const;

  /** Build a fresh expression of the same kind and field values as this one,
   *  but with a different type. Aborts for kinds that derive their type from
   *  their operands (e.g. relations); see supports_with_type_v in
   *  irep2_expr.cpp. */
  expr2tc with_type(const type2tc &new_type) const;

  bool operator==(const expr2t &ref) const;
  bool operator<(const expr2t &ref) const;
  bool operator!=(const expr2t &ref) const;

  /** Produce a human-readable representation of this expr.
   *  @param indent Number of spaces to indent the output string lines by
   *  @return String object containing textual expr representation.
   */
  std::string pretty(unsigned int indent = 0) const;

  /** Print the output of pretty() to stdout, for debugging and gdb.
   */
  DUMP_METHOD void dump() const;

  /** Calculate a hash/digest of the current expr.
   *  For use in hash data structures; produces a size_t digest via
   *  hash_combine over the node's fields (formerly a crc32).
   *  @return Hash value of this expr
   */
  size_t crc() const;

  /** Structural comparison. The expr_id check is done by the switch
   *  dispatcher inside, so callers don't have to gate the call on kind.
   *  Should normally be reached via operator==.
   *  @see type2t::cmp
   *  @param ref Expr object to compare this against
   *  @return True if objects are the same; false otherwise.
   */
  bool cmp(const expr2t &ref) const;

  /** Trinary structural ordering. Mirrors `cmp` but returns -1/0/+1;
   *  mismatched expr_ids are ordered by the id itself.
   *  @param ref Expr object to compare this against
   *  @return 0 If exprs are the same, 1 if this > ref, -1 if ref > this.
   */
  int lt(const expr2t &ref) const;

  /** Convert the fields of this expr to strings, for pretty().
   *  @param indent Number of spaces to indent continuation lines of multiline
   *         values by
   *  @return list of (field name, value) pairs
   */
  list_of_memberst tostring(unsigned int indent) const;

  /** Fetch a sub-operand.
   *  These can come out of any field that is an expr2tc, or contains them.
   *  No particular numbering order is promised.
   */
  const expr2tc *get_sub_expr(size_t idx) const;

  /** Count the number of sub-exprs there are.
   */
  size_t get_num_sub_exprs() const;

  /** Simplify an expression.
   *  Returns a new expression when a calculation or operation can be folded.
   *  @return Either a nil expr (null pointer contents) if nothing could be
   *          simplified or a simplified expression.
   */
  expr2tc simplify() const;

  /** Simplify with reassociation suppression.
   *  When @p suppress_reassoc is true, chain-root reassociation is skipped
   *  throughout the subtree, including below non-chain ops like modulus, so
   *  only peepholes run (e.g. on a freshly-rebuilt chain).
   *  External callers should prefer simplify_no_reassoc in
   *  @c util/expr/expr_reassociate.h over calling this overload directly. */
  expr2tc simplify(bool suppress_reassoc) const;

  /** Node-local, expr-specific simplification. Subclasses that can be
   *  simplified override this; the default returns nil.
   *
   *  simplify() normally calls this once the operands are simplified, so
   *  implementations need not recurse into them. The exceptions are and2t, or2t
   *  and if2t, for which it is also tried first on the original operands, and
   *  overflow2t, whose operand is never simplified beforehand.
   *  @return expr2tc A nil expression if no simplification applies, or a new
   *          simplified object if one does.
   */
  [[nodiscard]] virtual expr2tc do_simplify() const;

  /** Call a delegate on every expr2tc field of this expression, in K::fields
   *  order, and once per element of a vector<expr2tc> field. Any callable
   *  works; it is passed by non-owning `function_ref`, without allocation.
   *
   *  The lowercase version is const; the capitalised version is non-const, so
   *  it needs a mutable expr2t pointer from .get(). When modifying operands,
   *  preserving type correctness is imperative.
   *
   *  @param t A delegate to be called for each expression operand; must have
   *           a type of void f(const expr2tc &)
   */
  template <typename T>
  void foreach_operand(T &&t) const
  {
    const_op_delegate wrapped(t);
    foreach_operand_impl_const(wrapped);
  }

  template <typename T>
  void Foreach_operand(T &&t)
  {
    op_delegate wrapped(t);
    foreach_operand_impl(wrapped);
  }

  /** Instance of expr_ids recording this expr's kind. */
  const expr_ids expr_id;

  /** Type of this expr. All exprs have a type. */
  const type2tc type;

  // CRC cache; see commentary on type2t::crc_val.
  mutable std::atomic<size_t> crc_val;
};

inline bool is_nil_expr(const expr2tc &exp)
{
  return exp.get() == nullptr;
}

/** Node-identity test: true iff `a` and `b` refer to the very same node. This
 *  is *not* a value comparison: nodes are not interned, so distinct nodes can
 *  be structurally equal. Use it only for O(1) short-circuits where a false
 *  result is allowed for equal values; use `operator==` for equality. */
template <class T>
inline bool same_pointer(const irep_container<T> &a, const irep_container<T> &b)
{
  return a.get() == b.get();
}

inline bool is_nil_type(const type2tc &t)
{
  return t.get() == nullptr;
}

// For boost multi-index hashing,
inline std::size_t hash_value(const expr2tc &expr)
{
  return expr.crc();
}

/** Fetch string identifier for an expression.
 *  @param expr Expression to operate upon
 *  @return String containing class name of expression.
 */
std::string get_expr_id(const expr2t &expr);

/** Fetch string identifier for an expression.
 *  Like the expr2t equivalent with the same name, but de-ensapculates an
 *  expr2tc.
 */
static inline std::string get_expr_id(const expr2tc &expr)
{
  return get_expr_id(*expr);
}

/** Containers and field-walking infrastructure for irep2 nodes.
 *
 *  Each concrete kind (e.g. `add2t`, `if2t`, `array_type2t`) inherits
 *  directly from `expr2t` / `type2t` and carries:
 *
 *    static constexpr auto fields = std::make_tuple(&Kind::field1, ...);
 *    static std::string field_names[num_type_fields];
 *
 *  The generic_*<K> helpers in `irep2_dispatch.h` walk that tuple to implement
 *  the per-kind operations. The switch-on-id dispatchers on `expr2t` /
 *  `type2t` select K from the X-macro manifests (`expr_kinds.inc`,
 *  `type_kinds.inc`).
 *
 *  Each kind also has a factory `<kind>2tc(args...)` that wraps
 *  `make_irep<T>(args...)`, and the generated helpers `is_<kind>2t(expr)`,
 *  `to_<kind>2t(expr)` and `try_to_<kind>2t(expr)`. On a kind mismatch `to_*`
 *  throws `irep2_cast_error` and `try_to_*` returns `nullptr`. The non-const
 *  downcasts detach, like every mutable access to an irep_container.
 */
namespace esbmct
{
/** Maximum number of fields in an expr2t / type2t subclass; sizes the
 *  field_names[] arrays. */
const unsigned int num_type_fields = 6;

// ---------------------------------------------------------------------------
// Per-kind invariants for the flat irep2 layout.
//
// Each concrete kind exposes:
//   * A `static constexpr auto fields` tuple of member pointers covering its
//     user-visible storage. Pointers may refer to members of the kind itself
//     OR of its base (e.g. `&expr2t::type` for kinds whose type slot is part
//     of the trait set).
//   * A `static std::string field_names[num_type_fields]` array of labels for
//     the pretty-printer.
//
// `assert_kind_invariants<K>()` packages the two compile-time checks we want
// every concrete kind to satisfy:
//
//   1. `fields_cover_class<K>()` — the member pointers in K::fields that
//      refer to K (i.e. not to a base) collectively cover the derived-class
//      storage span, modulo trailing padding (< alignof(K)). If someone
//      adds a raw `BigInt extra;` to a kind and forgets to extend `fields`,
//      this fires.
//
//   2. The number of derived-class entries in K::fields is at most
//      num_type_fields, so the field_names[] array indexing in
//      generic_tostring is in-bounds.
//
// Instantiated for every kind from the switch dispatchers (each `case`
// references `K::fields`, which transitively forces the static_asserts in
// the helpers below). Adding a new kind without listing its fields gets a
// compile error from this site rather than a silent bug at cmp/crc/hash time.
// ---------------------------------------------------------------------------

template <class P>
struct member_traits;
template <class C, class M>
struct member_traits<M C::*>
{
  using class_t = C;
  using member_t = M;
};
template <class C, class M>
struct member_traits<const M C::*>
{
  using class_t = C;
  using member_t = M;
};

// Sizeof the i-th K::fields entry, but only if it refers to K itself
// (member pointers into the base class point at base storage, so they
// shouldn't be counted against the derived-class storage span).
template <class K, std::size_t I>
constexpr std::size_t nth_field_size_in_derived()
{
  using P = std::remove_cvref_t<decltype(std::get<I>(K::fields))>;
  using class_t = typename member_traits<P>::class_t;
  if constexpr (std::is_same_v<class_t, K>)
    return sizeof(typename member_traits<P>::member_t);
  else
    return 0;
}

template <class K, std::size_t... Is>
constexpr std::size_t sum_derived_field_sizes(std::index_sequence<Is...>)
{
  return (nth_field_size_in_derived<K, Is>() + ... + std::size_t{0});
}

template <class K, std::size_t... Is>
constexpr std::size_t count_derived_field_entries(std::index_sequence<Is...>)
{
  return (
    (std::is_same_v<
       typename member_traits<
         std::remove_cvref_t<decltype(std::get<Is>(K::fields))>>::class_t,
       K>
       ? std::size_t{1}
       : std::size_t{0}) +
    ... + std::size_t{0});
}

// Byte size of the members a kind *intentionally* leaves out of `fields`, and
// so out of cmp/crc/hash/tostring, declared by the kind as
// `static constexpr std::size_t excluded_field_bytes = ...;`. This stops
// `fields_cover_class` from reporting them as missed. Typical cases are source
// `locationt`s (esbmc/esbmc#4715) and `pragma_unroll_count`: they must travel
// with the node but not enter value identity. 0 for kinds without any.
template <class K, class = void>
struct kind_excluded_field_bytes
{
  static constexpr std::size_t value = 0;
};
template <class K>
struct kind_excluded_field_bytes<
  K,
  std::void_t<decltype(K::excluded_field_bytes)>>
{
  static constexpr std::size_t value = K::excluded_field_bytes;
};

// `fields_cover_class<K>()` — the sum of derived-class field sizes in
// K::fields must equal `sizeof(K) - sizeof(base)` (minus any declared
// `excluded_field_bytes`), modulo at most `alignof(K) - 1` bytes of trailing
// padding. Catches missed-member-in-tuple at compile time for any kind where
// the missed member is at least one byte larger than the existing trailing
// padding (which covers every realistic case — irep2 nodes use pointer-sized
// fields almost exclusively).
template <class K>
constexpr bool fields_cover_class()
{
  using fields_t = std::remove_cv_t<decltype(K::fields)>;
  constexpr std::size_t derived_storage = sizeof(K) -
                                          sizeof(typename K::base_type) -
                                          kind_excluded_field_bytes<K>::value;
  constexpr std::size_t covered = sum_derived_field_sizes<K>(
    std::make_index_sequence<std::tuple_size_v<fields_t>>{});
  return derived_storage - covered < alignof(K);
}

// `derived_field_count<K>()` — number of K::fields entries that live in K
// itself (not in K::base_type). Compared against num_type_fields to ensure
// the field_names[] indexing in generic_tostring stays in-bounds.
template <class K>
constexpr std::size_t derived_field_count()
{
  using fields_t = std::remove_cv_t<decltype(K::fields)>;
  return count_derived_field_entries<K>(
    std::make_index_sequence<std::tuple_size_v<fields_t>>{});
}

template <class K>
constexpr bool assert_kind_invariants()
{
  static_assert(
    fields_cover_class<K>(),
    "irep2 kind invariant: fields tuple does not cover the derived class "
    "storage. Either add the missing member pointer to the kind's "
    "`fields = std::make_tuple(...)`, or — if the member is intentionally "
    "excluded from cmp/crc/hash — list every non-excluded member explicitly "
    "and document the omission.");
  static_assert(
    derived_field_count<K>() <= num_type_fields,
    "irep2 kind invariant: this kind has more derived-class field entries "
    "than esbmct::num_type_fields. Either bump num_type_fields and the "
    "corresponding field_names[] arrays, or replace the fixed-size array "
    "with one sized by std::tuple_size_v<decltype(fields)>.");
  return true;
}

} // namespace esbmct

inline std::ostream &operator<<(std::ostream &out, const expr2tc &a)
{
  out << a->pretty(0);
  return out;
}

struct irep2_hash
{
  size_t operator()(const expr2tc &ref) const
  {
    return ref.crc();
  }
};

struct type2_hash
{
  size_t operator()(const type2tc &ref) const
  {
    return ref->crc();
  }
};

// Thrown by irep2_checked_type_cast / irep2_checked_expr_cast when the runtime
// id does not match the requested derived type. A bad to_*2t / to_*_type is
// always a logic bug; an exception makes it fail deterministically in every
// build mode and lets callers recover.
class irep2_cast_error : public std::logic_error
{
public:
  using std::logic_error::logic_error;
};

// Diagnose a bad to_* downcast and throw irep2_cast_error. Out-of-line and
// [[noreturn]] so the happy path stays a single compare+branch and the
// compiler does not pessimise the inlined helpers.
[[noreturn]] void
irep2_bad_type_cast(unsigned actual, unsigned expected, const char *target);
[[noreturn]] void
irep2_bad_expr_cast(unsigned actual, unsigned expected, const char *target);
[[noreturn]] void irep2_bad_family_cast(unsigned actual, const char *accessor);

// Checked downcasts for the type2t / expr2t hierarchies: one enum compare
// before the static_cast, in every build mode including NDEBUG.
template <typename Derived>
inline Derived &irep2_checked_type_cast(
  type2t &t,
  type2t::type_ids expected,
  const char *target_name)
{
  if (t.type_id != expected)
    irep2_bad_type_cast(t.type_id, expected, target_name);
  return static_cast<Derived &>(t);
}

template <typename Derived>
inline const Derived &irep2_checked_type_cast(
  const type2t &t,
  type2t::type_ids expected,
  const char *target_name)
{
  if (t.type_id != expected)
    irep2_bad_type_cast(t.type_id, expected, target_name);
  return static_cast<const Derived &>(t);
}

template <typename Derived>
inline Derived &irep2_checked_expr_cast(
  expr2t &e,
  expr2t::expr_ids expected,
  const char *target_name)
{
  if (e.expr_id != expected)
    irep2_bad_expr_cast(e.expr_id, expected, target_name);
  return static_cast<Derived &>(e);
}

template <typename Derived>
inline const Derived &irep2_checked_expr_cast(
  const expr2t &e,
  expr2t::expr_ids expected,
  const char *target_name)
{
  if (e.expr_id != expected)
    irep2_bad_expr_cast(e.expr_id, expected, target_name);
  return static_cast<const Derived &>(e);
}

#endif /* IREP2_H_ */
