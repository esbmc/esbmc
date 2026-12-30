#include <assert.h>
#include <stdint.h>

int main()
{
  _Alignas(8) unsigned char a[16];
  assert((intptr_t)(a + 3) % 8 == 3);
}
