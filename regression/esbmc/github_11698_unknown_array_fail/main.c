#include <assert.h>
#include <stdio.h>
#include <string.h>
char nondet_char(void);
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
}
