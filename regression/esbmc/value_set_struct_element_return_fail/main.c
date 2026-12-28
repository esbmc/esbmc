#include <stdlib.h>
struct w { int *p[2]; };
struct w get(int **v)
{
  struct w a = *(struct w *)v;
  return a;
}
struct w get2(int **v) { struct w b = get(v); return b; }
int main()
{
  int x = 1, y = 2;
  int **v = malloc(2 * sizeof *v);
  if (!v) return 0;
  v[0] = &x; v[1] = &y;
  struct w r = get2(v);
  __ESBMC_assert(*r.p[1] == 1 && *r.p[0] == 1, "targets survive the return");
}
