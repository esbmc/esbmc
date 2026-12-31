#include <assert.h>
#include <stdlib.h>

int main(void)
{
  int *p = NULL;
  int *q = realloc(p, 0);
  /* realloc(NULL, 0) is malloc(0), which may return a non-null pointer. */
  assert(q == NULL);
  return 0;
}
