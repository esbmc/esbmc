// The loop frees what buf points to and later writes through it. The step
// keeps no record of what earlier iterations freed, so with pointer checks on
// it must not cover the write by havocking the object (#9788).
#include <stdlib.h>
static char *buf;
int main(void)
{
  buf = malloc(4);
  if (!buf)
    return 0;
  for (unsigned i = 0; i < 200; i++)
  {
    if (i == 1)
      free(buf);
    if (i == 4)
      buf[0] = 1;
  }
  return 0;
}
