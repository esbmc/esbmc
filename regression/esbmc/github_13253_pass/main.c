#include <stddef.h>

int main()
{
  int a[4];
  int *p = &a[2];
  int *q = p + (size_t)-1;
  __ESBMC_assert(p - q == 1, "one element back");
}
