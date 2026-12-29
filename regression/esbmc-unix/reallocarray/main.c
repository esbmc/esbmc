#include <assert.h>
#include <stdlib.h>
#include <stdint.h>

// not in the SDK of macOS
void *reallocarray(void *ptr, size_t nmemb, size_t size);

int main(void)
{
  int *p = malloc(2 * sizeof *p);
  p[1] = 7;
  // the size overflows, so p stays allocated
  assert(reallocarray(p, SIZE_MAX / 2, sizeof *p) == NULL);
  int *q = reallocarray(p, 3, sizeof *q);
  if (!q)
  {
    free(p);
    return 0;
  }
  q[2] = 8;
  assert(q[1] == 7);
  free(q);
}
