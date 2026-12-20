// As github_9788_free_in_loop_fail, but realloc moves the object (#9788).
#include <stdlib.h>
static char *buf;
int main(void)
{
  buf = malloc(4);
  if (!buf)
    return 0;
  for (unsigned i = 0; i < 200; i++)
  {
    if (i == 1 && !realloc(buf, 8))
      return 0;
    if (i == 4)
      buf[0] = 1;
  }
  return 0;
}
