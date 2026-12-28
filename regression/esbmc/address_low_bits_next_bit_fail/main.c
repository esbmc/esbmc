#include <assert.h>
#include <stdint.h>

int main()
{
  _Alignas(16) unsigned char a[16];
  assert(((uintptr_t)a & 16) == 0);
}
