#include <assert.h>
#include <stdlib.h>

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
  *p = 9;
  assert(y <= 7);
}
