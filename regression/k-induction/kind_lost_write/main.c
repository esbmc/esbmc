#include <assert.h>
#include <stdlib.h>

int main(void)
{
  int *a = malloc(sizeof(int)), *b = malloc(sizeof(int));
  if (!a || !b)
    return 0;
  *b = 0;
  int *p = a, *q = b;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  *p = 1;
  assert(*b == 1);
}
