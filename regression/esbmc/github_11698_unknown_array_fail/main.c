#include <assert.h>
#include <stdio.h>
#include <string.h>
char nondet_char(void);
unsigned nondet_uint(void);
int main(void)
{
  char c = nondet_char();
  char f[3] = {c, 'b', '\0'};
  char d[4] = "zzz";
  sprintf(d, f);
  assert(d[0] == '\0');
  char g[2] = {'a', 'b'};
  char e[4] = "zzz";
  sprintf(e, g);
  assert(e[0] == 'a');
  char h[4];
  memset(h, 'a', sizeof h);
  char k[8] = "zzzzzzz";
  sprintf(k, h);
  assert(k[0] == '\0');
  char p[3] = "%d";
  unsigned i = nondet_uint();
  if (i > 1)
    return 0;
  char q[8] = "zzzzzzz";
  sprintf(q, &p[i], 5);
  assert(q[0] == '5');
}
