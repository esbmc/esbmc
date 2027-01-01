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
  // Before C++17, new ignores an extended alignment (P0035R4)
  assert((uintptr_t)p % 32 == 0);
  delete p;
}
