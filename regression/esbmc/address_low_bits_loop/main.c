#include <assert.h>
#include <stdint.h>

int main()
{
  _Alignas(8) unsigned char a[16];
  uintptr_t p = (uintptr_t)(a + 3);
  uintptr_t up = (p + 7) & -(uintptr_t)8;
  unsigned round = 0, mask = 0, rem = 0;
  for (uintptr_t i = 0; i < up - p; i++)
    round++;
  for (uintptr_t i = 0; i < (p & 7); i++)
    mask++;
  for (uintptr_t i = 0; i < p % 8; i++)
    rem++;
  assert(round == 5 && mask == 3 && rem == 3);
}
