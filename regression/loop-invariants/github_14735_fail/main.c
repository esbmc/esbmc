/* esbmc/esbmc#14735: the interleaving explored first violates only "s is 3",
   against the weak invariant. main may also run before the thread, which
   violates "x is 1" in the program itself. */
#include <pthread.h>
int x = 0;
void *t(void *a)
{
  x = 1;
  return 0;
}
int main(void)
{
  pthread_t p;
  int i = 0, s = 0;
  pthread_create(&p, 0, t, 0);
  __ESBMC_assert(x == 1, "x is 1");
  pthread_join(p, 0);
  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    i++;
  }
  __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
