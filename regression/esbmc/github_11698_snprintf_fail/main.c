#include <assert.h>
#include <stdio.h>
_Bool nondet_bool(void);
int main(void)
{
  const char *f = nondet_bool() ? "" : "x";
  char d[3] = "ab";
  snprintf(d, sizeof d, f);
  assert(d[0] == 'a');
}
