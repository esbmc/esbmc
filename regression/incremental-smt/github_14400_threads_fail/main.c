/* esbmc/esbmc#14400: as esbmc-unix/github_14400_fail, with the solver
   that ran during symex still holding the model. */
#include <pthread.h>
int x, y;
void *t(void *arg)
{
  y = 1;
  __ESBMC_assert(x != 1, "x is not 1");
  return 0;
}
int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  __ESBMC_assert(y != 1, "y is not 1");
  x = 1;
  return 0;
}
