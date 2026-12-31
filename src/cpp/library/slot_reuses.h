#pragma once

#if __cplusplus >= 201103L

namespace std
{
// How often an insert into an unordered container has reused each erased slot,
// modulo 4: one mask holds the low bits and one the high bits. An iterator
// keeps a copy, so one to the erased element stays invalid. Exact counts would
// need an array, whose presence in the container makes Z3 much slower.
struct __esbmc_slot_reuses
{
  unsigned long long low_ = 0;
  unsigned long long high_ = 0;

  void add(size_t slot)
  {
    high_ ^= low_ & (1ULL << slot);
    low_ ^= 1ULL << slot;
  }

  bool differ(const __esbmc_slot_reuses &other, size_t slot) const
  {
    return (((low_ ^ other.low_) | (high_ ^ other.high_)) >> slot) & 1;
  }
};
} // namespace std

#endif // __cplusplus >= 201103L
