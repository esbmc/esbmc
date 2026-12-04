#include <stddef.h>

size_t nondet_size(void);

int main(void)
{
  size_t len = nondet_size();
  __CPROVER_assume(len > 0 && len <= 4);
  unsigned char tmp[len];
  const unsigned char *q = tmp;
  unsigned char x = q[len - 1];
  (void)x;
  return 0;
}
