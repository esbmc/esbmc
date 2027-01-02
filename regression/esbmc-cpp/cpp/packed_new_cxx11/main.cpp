#include <cassert>
#include <cstdint>

struct __attribute__((packed, aligned(32))) S
{
  int i;
};
union __attribute__((packed, aligned(32))) U
{
  int i;
};

int main()
{
  // Before C++17, new ignores an extended alignment
  S *s = new S;
  U *u = new U[2];
  assert((uintptr_t)s % 16 == 0);
  assert((uintptr_t)u % 16 == 0);
}
