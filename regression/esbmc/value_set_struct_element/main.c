#include <stdlib.h>
struct pair { int *p[2]; };
struct elem { struct pair a; char tag; };
int main()
{
  int x = 1, y = 2;
  struct elem e = {{{&x, &y}}, 0};
  struct elem *v = malloc(2 * sizeof *v);
  if (!v)
    return 0;
  v[0] = e;
  struct pair r = v[0].a;
  *r.p[1] = 7;
  __ESBMC_assert(y == 7 && x == 1, "write reaches y only");
  free(v);
}
