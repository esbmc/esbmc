/* #13861: a use of the old block after a realloc through a function pointer. */
#include <stdlib.h>

int main(void)
{
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 0;
  void *(*resize)(void *, size_t) = realloc;
  int *q = resize(p, 2 * sizeof(int));
  if (!q)
    return 0;
  return *p;
}
