#include <assert.h>
#include <stddef.h>

int main(void)
{
  char c = 1;
  char *p = &c;
  void *q = p;
  if (p == NULL)
    return 1;
  if (p != q || NULL == p)
    c = 2;
  assert(c == 2);
  return 0;
}
