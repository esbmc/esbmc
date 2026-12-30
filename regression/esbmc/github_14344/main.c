#include <assert.h>
#include <stddef.h>

int main(void)
{
  char c = 1;
  char *p = &c;
  void *q = p;
  assert(p != NULL);
  assert(p == q);
  assert((char *)16 == (void *)16);
  assert((char *)16 != (void *)32);
  return 0;
}
