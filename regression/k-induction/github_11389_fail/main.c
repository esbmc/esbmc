#include <stdlib.h>
static char *buf;
volatile char sink;
int main(void)
{
  buf = malloc(4);
  if (!buf)
    return 0;
  buf[0] = 0;
  for (unsigned i = 0; i < 20; i++)
  {
    if (i == 3)
      free(buf);
    if (i == 13)
      sink = buf[0];
  }
  return 0;
}
