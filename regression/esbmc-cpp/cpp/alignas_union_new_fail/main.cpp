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
  // Only a multiple of 32 is guaranteed
  assert((uintptr_t)p % 64 == 0);
  delete p;
}
