#include <assert.h>
#include <stdlib.h>

void store(int *);

int main(void)
{
  int y = 7, *p = malloc(sizeof(int)), *q = &y;
  if (!p)
    return 0;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  store(p);
  assert(y == 7);
}
