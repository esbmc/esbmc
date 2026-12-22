// Only the old object's bytes are copied: past them the grown object is
// still nondet.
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
  assert(b[250] == 0);
  free(b);
  return 0;
}
