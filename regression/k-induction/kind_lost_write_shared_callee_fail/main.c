#include <assert.h>
#include <stdlib.h>

void set(int *r, int v)
{
  *r = v;
}

int main(void)
{
  int y = 7, z, *p = malloc(sizeof(int)), *q = &y;
  if (!p)
    return 0;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
    set(&z, i);
  }
  set(p, 1);
  assert(y == 7);
}
