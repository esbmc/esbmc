#include <stdio.h>
_Bool nondet_bool(void);
int main(void)
{
  const char *f = nondet_bool() ? "" : "x";
  char *d = "ab";
  sprintf(d, f);
}
