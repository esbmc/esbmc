#include <assert.h>
#include <stdio.h>
char nondet_char(void);
int main(void)
{
  char f[2];
  f[0] = nondet_char();
  f[1] = '\0';
  char d[3] = "ab";
  sprintf(d, f);
  assert(d[0] == 'a');
}
