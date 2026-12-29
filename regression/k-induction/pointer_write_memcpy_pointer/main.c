#include <string.h>

/* The loop writes through a pointer memcpy put in place. */
int nondet_int(void);

int main(void)
{
  int x = 0;
  int *src = &x;
  int *dst;
  memcpy(&dst, &src, sizeof src);

  while (nondet_int())
  {
    if (*dst < 10)
      *dst = *dst + 1;
  }
  __ESBMC_assert(x <= 10, "bounded");
  return 0;
}
