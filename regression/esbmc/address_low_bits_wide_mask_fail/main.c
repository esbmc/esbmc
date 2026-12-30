#include <assert.h>
#include <stdint.h>

int main()
{
  _Alignas(8) unsigned char a[16];
  assert(((uintptr_t)a & 63) == 0);
}
