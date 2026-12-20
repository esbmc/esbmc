#include <pthread.h>
int nondet_int();
int x;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  x = 1;
  pthread_mutex_unlock(&m);
  return NULL;
}
int main()
{
  pthread_t th;
  pthread_create(&th, NULL, t, NULL);
  pthread_mutex_lock(&m);
  if (x)
  {
    int y = nondet_int();
    __ESBMC_assume(y > 0 && y < 0);
    __ESBMC_assert(y != 3, "dead");
  }
  pthread_mutex_unlock(&m);
  pthread_join(th, NULL);
}
