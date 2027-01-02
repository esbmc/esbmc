// #9788: a loop writes through a global pointer to a heap object allocated
// before the loop; with pointer checks on, the inductive step havocs it.
#include <stdlib.h>
extern int __VERIFIER_nondet_int(void);
static char *buf;
int main(void)
{
  buf = malloc(200);
  int n = __VERIFIER_nondet_int();
  if (!buf || n < 1 || n >= 200)
    return 0;
  for (int i = 0; i < n; i++)
    buf[i] = 'a';
  free(buf);
  return 0;
}
