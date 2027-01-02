#include <pthread.h>

int nondet_int();
int x;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;

void f(int v)
{
  __ESBMC_assert(v != -5, "pos");
}

void *task(void *arg)
{
  pthread_mutex_lock(&m);
  x = 1;
  pthread_mutex_unlock(&m);
  return NULL;
}

int main()
{
  pthread_t th;
  int y = nondet_int();
  __ESBMC_assume(y > 0);
  pthread_create(&th, NULL, task, NULL);
  f(y);
  pthread_mutex_lock(&m);
  x = 2;
  __ESBMC_assume(y < 0);
  f(y);
  pthread_mutex_unlock(&m);
}
