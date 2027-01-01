/* Three bytes of *p are written, so only the last one is an input. */
#include <stdlib.h>
int main(void)
{
  unsigned *p = malloc(sizeof(unsigned));
  for (int i = 0; i < 3; i++)
    ((unsigned char *)p)[i] = 1;
  __ESBMC_assert(*p < 0x01010101 || *p > 0x02010101, "last byte");
  return 0;
}
