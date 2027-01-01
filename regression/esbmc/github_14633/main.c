#include <assert.h>
#include <string.h>

_Bool nondet_bool(void);

int main(void)
{
  unsigned a[4] = {1, 2, 3, 4};
  unsigned char b[16] = {0};
  _Bool c = nondet_bool();
  void *d = (void *)b;
  if (c)
    d = a + 1;
  memmove(d, a, 3 * sizeof(unsigned));
  assert(!c || (a[1] == 1 && a[2] == 2 && a[3] == 3));
}
