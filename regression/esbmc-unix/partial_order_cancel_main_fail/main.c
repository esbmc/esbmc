#include <assert.h>
#include <pthread.h>

int a, b;

void *t(void *arg)
{
  __ESBMC_atomic_begin();
  assert(a == b);
  __ESBMC_atomic_end();
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_cancel(pthread_self());
  a = 1;
  pthread_testcancel();
  b = 1;
  return 0;
}
