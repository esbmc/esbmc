/* esbmc/esbmc#13210: the base-case cut-loop recorder of the parallel driver
   dereferenced the runtime equation that --smt-thread-guard needs. */
#include <pthread.h>

int g = 0;

void *t(void *arg)
{
  g = 1;
  return 0;
}

int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  for (int i = 0; i < 2; i++)
    __ESBMC_assert(g == 0 || g == 1, "g is 0 or 1");
  return 0;
}
