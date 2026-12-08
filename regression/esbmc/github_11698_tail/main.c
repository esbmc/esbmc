#include <assert.h>
#include <stdio.h>
struct pair
{
  char a[2];
  char b[2];
};
_Bool nondet_bool(void);
int main(void)
{
  const char *f = nondet_bool() ? "" : "x";
  char e[2] = "z";
  char d[4] = "abc";
  struct pair p = {"x", "y"};
  sprintf(d + 1, f);
  sprintf(p.b, f);
  snprintf(e, 0, f);
  assert(d[0] == 'a' && p.a[0] == 'x' && e[0] == 'z' && e[1] == '\0');
}
