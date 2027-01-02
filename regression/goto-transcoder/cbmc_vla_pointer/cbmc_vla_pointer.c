#include <stddef.h>

size_t nondet_size(void);

int main(void)
{
  size_t len = nondet_size();
  __CPROVER_assume(len > 0 && len <= 4);
  unsigned char c[len];
  const unsigned char *pc = c;
  unsigned char x = pc[len - 1];
  // The size is in bytes and covers every dimension.
  int a[len][len];
  const int *pa = &a[0][0];
  int y = pa[len * len - 1];
  (void)x;
  (void)y;
  return 0;
}
