#include <cassert>
#include <cstdint>

union alignas(32) U
{
  int a;
  char c[32];
};

int main()
{
  U *p = new U;
  U *q = new U[2];
  // [expr.new]: an over-aligned type gets storage of its own alignment
  assert((uintptr_t)p % 32 == 0);
  assert((uintptr_t)q % 32 == 0);
  delete p;
  delete[] q;
}
