#pragma once

#if __cplusplus >= 201103L

#  include "slot_reuses.h"
#  include <utility>

namespace std
{
// The elements of one unordered container.
template <typename Element>
struct __esbmc_slots
{
  // 64 slots keep the array small: with std::string's inline buffer, 1024 made
  // one container ~140KB, and solver encodings timed out.
  static const size_t MAX_SIZE = 64;

  // [unord.req]: erase invalidates only the erased elements, so erase sets the
  // slot's bit in dead_ instead of moving the later elements down (one bit per
  // slot, so MAX_SIZE is at most 64). size_ counts the slots in use, erased
  // ones included; erased_ the erased ones.
  Element data_[MAX_SIZE];
  size_t size_ = 0;
  size_t erased_ = 0;
  unsigned long long dead_ = 0;
  // [unord.req.general]: rehashing invalidates iterators, not references, so
  // the elements stay put and each iterator records the count it was made at.
  size_t rehashes_ = 0;
  __esbmc_slot_reuses reuses_;
  // The numbers in __esbmc_swap_table of the elements held before the first
  // swap, and of those held now. Both are 0 until that swap.
  size_t first_id_ = 0;
  size_t id_ = 0;
};

// Where the elements with each number are. A swap copies them between two
// containers, but an iterator has to follow its element ([container.reqmts]).
template <typename Element>
struct __esbmc_swap_table
{
  static size_t count_;
  __attribute__((
    annotate("__ESBMC_inf_size"))) static __esbmc_slots<Element> *slots_[1];

  // The container that held the elements with each number first.
  __attribute__((
    annotate("__ESBMC_inf_size"))) static __esbmc_slots<Element> *born_[1];

  // To call when slots is assigned to. <map> and <list> assign to raw storage,
  // where the numbers are arbitrary; those that are right have to stay.
  static void check_ids(__esbmc_slots<Element> &slots)
  {
    __ESBMC_atomic_begin();
    if (
      count_ == 0 || slots_[slots.id_] != &slots ||
      born_[slots.first_id_] != &slots)
    {
      slots.first_id_ = slots.id_ = 0;
    }
    __ESBMC_atomic_end();
  }

  static void number(__esbmc_slots<Element> &slots)
  {
    if (slots.id_ == 0)
    {
      slots.first_id_ = slots.id_ = ++count_;
      born_[count_] = &slots;
    }
  }

  // To call once the elements themselves are swapped.
  static void swap(__esbmc_slots<Element> &a, __esbmc_slots<Element> &b)
  {
    std::swap(a.rehashes_, b.rehashes_);
    std::swap(a.reuses_, b.reuses_);
    __ESBMC_atomic_begin();
    number(a);
    number(b);
    // Not std::swap: --data-races-check then reports a race that is none.
    size_t id = a.id_;
    a.id_ = b.id_;
    b.id_ = id;
    slots_[a.id_] = &a;
    slots_[b.id_] = &b;
    __ESBMC_atomic_end();
  }
};

template <typename Element>
size_t __esbmc_swap_table<Element>::count_ = 0;

template <typename Element>
__attribute__((annotate("__ESBMC_inf_size"))) __esbmc_slots<Element>
  *__esbmc_swap_table<Element>::slots_[1];

template <typename Element>
__attribute__((annotate("__ESBMC_inf_size"))) __esbmc_slots<Element>
  *__esbmc_swap_table<Element>::born_[1];

// What the iterators of the unordered containers share.
template <typename Element>
class __esbmc_slot_cursor
{
  // The past-the-end position. It is not the slot count, which grows: insert
  // may leave iterators valid ([unord.req.general]), end() included.
  static const size_t END = (size_t)-1;

  __esbmc_slots<Element> *made_in_;
  size_t id_;
  size_t made_at_;
  __esbmc_slot_reuses reuses_seen_;

public:
  size_t pos_;

  __esbmc_slot_cursor() : made_in_(nullptr), id_(0), made_at_(0), pos_(END)
  {
  }

  // The iterator types keep the constness of slots.
  __esbmc_slot_cursor(const __esbmc_slots<Element> &slots, size_t position)
    : made_in_(const_cast<__esbmc_slots<Element> *>(&slots)),
      id_(slots.id_),
      made_at_(slots.rehashes_),
      reuses_seen_(slots.reuses_),
      pos_(position < slots.size_ ? position : END)
  {
  }

  __esbmc_slots<Element> *slots() const
  {
    if (made_in_ == nullptr)
    {
      return nullptr;
    }
    size_t id = id_ != 0 ? id_ : made_in_->first_id_;
    return id == 0 ? made_in_ : __esbmc_swap_table<Element>::slots_[id];
  }

  bool is_valid() const
  {
    const __esbmc_slots<Element> *in = slots();
    return pos_ != END && pos_ < in->size_ && !((in->dead_ >> pos_) & 1) &&
           made_at_ == in->rehashes_ && !in->reuses_.differ(reuses_seen_, pos_);
  }

  // Valid, or past the end: what either end of a range may be.
  bool is_valid_bound() const
  {
    return is_valid() || (pos_ == END && made_at_ == slots()->rehashes_);
  }

  void advance()
  {
    const __esbmc_slots<Element> *in = slots();
    ++pos_;
    while (pos_ < in->size_ && ((in->dead_ >> pos_) & 1))
    {
      ++pos_;
    }
    if (pos_ >= in->size_)
    {
      pos_ = END;
    }
    reuses_seen_ = in->reuses_;
  }

  bool same_position(const __esbmc_slot_cursor &other) const
  {
    return slots() == other.slots() && pos_ == other.pos_;
  }
};
} // namespace std

#endif // __cplusplus >= 201103L
