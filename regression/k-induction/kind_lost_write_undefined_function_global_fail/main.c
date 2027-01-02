#include <assert.h>
#include <stdlib.h>

extern int *p;
void store(void);

int main(void)
{
  int y = 7, *q = &y;
  p = malloc(sizeof(int));
  if (!p)
    return 0;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  store();
  assert(y == 7);
}
