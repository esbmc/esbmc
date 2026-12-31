#include <cassert>
#include <cstdint>

struct alignas(32) T
{
  int a;
  char c[32];
};

int main()
{
  T *p = new T;
  // new still returns storage aligned to max_align_t
  assert((uintptr_t)p % 16 == 0);
  delete p;
}
