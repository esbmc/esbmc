#include <assert.h>
#include <stdio.h>
struct rec
{
  char name[4];
  int id;
};
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  const char *f = nondet_bool() ? "" : "x";
  int x = 0;
  sprintf((char *)&x, f);
  assert(x == 0);
  struct rec r = {"abc", 7};
  unsigned i = nondet_uint();
  if (i > 2)
    return 0;
  sprintf(r.name + i, f);
  assert(r.name[2] == 'c');
}
