/* #10990: no bound unwinds the threads' loops, and the spawn turns the
 * inductive step off, so k-induction proves nothing. */
#include <pthread.h>
#include <assert.h>
_Bool nondet_bool();
int x;
void *t(void *arg)
{
  while (nondet_bool())
  {
    __ESBMC_atomic_begin();
    int r = x;
    x = r + 1;
    __ESBMC_atomic_end();
  }
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x >= 0);
  return 0;
}
