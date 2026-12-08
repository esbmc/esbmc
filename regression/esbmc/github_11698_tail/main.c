#include <assert.h>
#include <stdio.h>
struct rec
{
  char a[2];
  char b[2];
  int id;
};
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  const char *f = nondet_bool() ? "" : "x";
  char d[4] = "abc";
  sprintf(d + 1, f);
  struct rec r = {"x", "y", 7};
  sprintf(r.b, f);
  char e[2] = "z";
  snprintf(e, 0, f);
  char s[8] = "abcdefg";
  unsigned i = nondet_uint();
  if (i < 1 || i > 6)
    return 0;
  snprintf(s + i, 1, f);
  char a[2] = "p", b[2] = "q";
  char *p = nondet_bool() ? a : b;
  sprintf(p, f);
  char m[2][4] = {"abc", "def"};
  sprintf(m[0], f);
  assert(d[0] == 'a' && r.a[0] == 'x' && r.id == 7);
  assert(e[0] == 'z' && e[1] == '\0');
  assert(s[0] == 'a' && s[7] == '\0');
  assert(p != a || b[0] == 'q');
  assert(m[1][0] == 'd');
}
