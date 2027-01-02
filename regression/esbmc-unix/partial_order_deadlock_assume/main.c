/* #10990: the assumption rules out the path that locks in the other order. */
#include <pthread.h>
pthread_mutex_t a = PTHREAD_MUTEX_INITIALIZER, b = PTHREAD_MUTEX_INITIALIZER;
int nondet_int(void);
void *t(void *arg)
{
  pthread_mutex_lock(&b);
  pthread_mutex_lock(&a);
  pthread_mutex_unlock(&a);
  pthread_mutex_unlock(&b);
  return 0;
}
int main()
{
  int n = nondet_int();
  __ESBMC_assume(n == 0);
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  if (n)
  {
    pthread_mutex_lock(&a);
    pthread_mutex_lock(&b);
    pthread_mutex_unlock(&b);
    pthread_mutex_unlock(&a);
  }
  pthread_join(id, 0);
  return 0;
}
