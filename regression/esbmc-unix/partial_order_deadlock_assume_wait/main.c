/* #10990: t1 ends holding m, so main's lock waits forever, but t2's
   assumption fails, which rules every execution out: t2 neither waits nor
   finishes. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int flag;
void *t1(void *arg)
{
  pthread_mutex_lock(&m);
  return 0;
}
void *t2(void *arg)
{
  __ESBMC_assume(flag);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_mutex_lock(&m);
  return 0;
}
