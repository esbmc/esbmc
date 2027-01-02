#include <string.h>

/* A step that missed the write through dst would prove this before the base
   case reaches the violation. */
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
  __ESBMC_assert(x <= 5, "bounded");
  return 0;
}
