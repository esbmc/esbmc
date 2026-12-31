#include <assert.h>
#include <stdlib.h>

int nondet_int(void);

int main(void)
{
  size_t n = sizeof(int);
  void *p = NULL;
  if (nondet_int())
  {
    p = malloc(n);
    if (!p)
      return 0;
    *(int *)p = 5;
  }
  int was_allocated = p != NULL;

  void *old = p;
  p = realloc(p, 2 * n);
  if (!p)
  {
    free(old);
    return 0;
  }
  if (was_allocated)
    assert(((int *)p)[0] == 5);
  ((int *)p)[1] = 7;

  old = p;
  p = realloc(p, 3 * n);
  if (!p)
  {
    free(old);
    return 0;
  }
  assert(((int *)p)[1] == 7);
  free(p);
  return 0;
}
