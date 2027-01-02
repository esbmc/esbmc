// As github_14721_integer_fail, with the address in an array in a struct.
#include <stdint.h>
struct T
{
  uintptr_t u[2];
  int n;
};
int main(void)
{
  unsigned a[20] = {0};
  struct T t = {{0, (uintptr_t)a}, 0};
  __ESBMC_loop_invariant(t.n >= 0 && t.n <= 3);
  while (t.n < 3)
  {
    t.u[1] += 4;
    t.n++;
  }
  *(unsigned *)t.u[1] = 1;
  __ESBMC_assert(a[3] == 0, "the write after the loop");
}
