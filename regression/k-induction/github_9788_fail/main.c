// #9788: the inductive step must havoc the heap object buf points to, or it
// starts from buf[0] == 0 and proves the assertion before the base case
// reaches the fourth iteration.
#include <assert.h>
#include <stdlib.h>
extern int __VERIFIER_nondet_int(void);
static char *buf;
int main(void)
{
  buf = malloc(200);
  int n = __VERIFIER_nondet_int();
  if (!buf || n < 1 || n >= 200)
    return 0;
  buf[0] = 0;
  for (int i = 0; i < n; i++)
  {
    assert(buf[0] < 3);
    buf[0] = buf[0] + 1;
  }
  free(buf);
  return 0;
}
