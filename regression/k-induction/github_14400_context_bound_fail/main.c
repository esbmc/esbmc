/* esbmc/esbmc#14400: z is not 1 fails only with more context switches than the
   bound at which y is 1 fails. */
#include <pthread.h>
int x, y, z;
void *t(void *arg)
{
  y = 1;
  __ESBMC_assert(z != 1, "z is not 1");
  x = 1;
  return 0;
}
int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  __ESBMC_atomic_begin();
  if (y == 1)
    z = 1;
  __ESBMC_assert(y == 1, "y is 1");
  __ESBMC_assume(y == 1);
  __ESBMC_atomic_end();
  return 0;
}
