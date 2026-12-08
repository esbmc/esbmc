#include <assert.h>
#include <stdio.h>

int main(void)
{
  const char *lit = "x";
  char f[1] = "";
  char d[3] = "ab";
  char e[3] = "ab";
  sprintf(d, lit);
  sprintf(e, f);
  assert(d[0] == 'x' && d[1] == '\0');
}
