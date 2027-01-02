#include <stdlib.h>
union u
{
  int *p[2];
  char raw[16];
};
struct __attribute__((packed)) elem
{
  char tag;
  int *p[2];
  union u q;
};
int main()
{
  int x = 1, y = 2;
  struct elem e = {0, {&x, &y}, {{&y, &x}}};
  struct elem *v = malloc(2 * sizeof *v);
  if (!v)
    return 0;
  v[1] = e;
  struct elem r = v[1];
  __ESBMC_assert(*r.p[1] == 2 && *r.q.p[1] == 1, "targets");
  free(v);
}
