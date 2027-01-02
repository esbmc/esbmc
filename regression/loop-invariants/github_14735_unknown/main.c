/* esbmc/esbmc#14735: the interleaving explored first violates "s is 3", only
   against the weak invariant, and the last one does not reach the claim. The
   run stays UNKNOWN. */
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
  int seen = x;
  pthread_join(p, 0);
  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    i++;
  }
  if (seen)
    __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
