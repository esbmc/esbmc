/* Copying a struct copies its padding, which is not a use of it. */
#include <stdlib.h>
struct s
{
  char x;
  int y;
};
int main(void)
{
  struct s a, b;
  struct s *p = malloc(sizeof(*p));
  __ESBMC_assume(p && a.x == 1 && b.x == 1 && b.y == 1);
  if (a.y <= 3)
    a = b;
  *p = a;
  __ESBMC_assert(p->y < 5 || p->y > 6, "copied member");
  return 0;
}
