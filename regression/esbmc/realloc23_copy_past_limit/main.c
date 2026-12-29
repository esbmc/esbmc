// 200 bytes are past --max-symbolic-realloc-copy's 128: realloc copied only
// the first 128 and left b[150] nondet.
#include <assert.h>
#include <stdlib.h>

int main()
{
  char *a = (char *)malloc(200);
  if (!a)
    return 0;
  a[150] = 7;

  char *b = (char *)realloc(a, 300);
  if (!b)
  {
    free(a);
    return 0;
  }
  assert(b[150] == 7);

  char *c = (char *)realloc(b, 160);
  if (!c)
  {
    free(b);
    return 0;
  }
  assert(c[150] == 7);
  free(c);
  return 0;
}
