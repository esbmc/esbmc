#include <pthread.h>
#include <assert.h>
int stop;
void *halts(void *a)
{
  if (stop)
    __ESBMC_assume(0);
  return 0;
}
void *late(void *a)
{
  assert(!stop);
  return 0;
}
int main(void)
{
  pthread_t t1, t2;
  stop = __VERIFIER_nondet_int();
  pthread_create(&t1, 0, halts, 0);
  pthread_join(t1, 0);
  pthread_create(&t2, 0, late, 0);
  pthread_join(t2, 0);
  return 0;
}
