/* esbmc/esbmc#14400: both claims hold in every schedule. */
#include <pthread.h>
int x;
void *t(void *arg)
{
  __ESBMC_assert(x != 2, "x is not 2");
  x = 1;
  return 0;
}
int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  __ESBMC_assert(x != 2, "x is not 2 in main");
  return 0;
}
