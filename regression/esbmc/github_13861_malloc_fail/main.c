/* #13861: a block from malloc through a function pointer has the size asked. */
#include <stdlib.h>

int main(void)
{
  void *(*alloc)(size_t) = malloc;
  char *p = alloc(4);
  if (p)
    p[4] = 1;
  return 0;
}
