// The first loop can leave p without an object in the inductive step. A
// candidate whose check would drop the write through p is dropped instead.
#include <stdlib.h>
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0, other = 0;
  unsigned *p = &y, *q = &other;
  void *cells[2] = {p, q};
  for (int i = 0; i < 2; i++)
  {
    void *t = cells[0];
    cells[0] = cells[1];
    cells[1] = t;
  }
  p = cells[0];
  while (nondet_int())
  {
    x++;
    y++;
    if (x == 5)
      *p += 1;
  }
  __ESBMC_assert(y == x, "equal");
  return 0;
}
