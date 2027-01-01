#include <cassert>
#include <atomic>

int main()
{
  std::atomic<int> a(6);
  assert((a |= 1) == 7);
  assert((a &= 3) == 3);
  assert((a ^= 1) == 2);

  int x[4] = {1, 2, 3, 4};
  std::atomic<int *> p(x);
  p += 2;
  assert(*p.load() == 3);
  p -= 1;
  assert(*p.load() == 2);

  std::atomic_store(&a, 4);
  assert(std::atomic_load(&a) == 4);
  assert(std::atomic_fetch_add(&a, 2) == 4);
  assert(std::atomic_exchange(&a, 1) == 6);

  int expected = 5;
  assert(!std::atomic_compare_exchange_strong(&a, &expected, 9));
  assert(expected == 1);
  assert(std::atomic_compare_exchange_strong(&a, &expected, 9));
  assert(a == 9);

  std::atomic_flag f = ATOMIC_FLAG_INIT;
  assert(!std::atomic_flag_test_and_set(&f));
  assert(std::atomic_flag_test_and_set(&f));
}
