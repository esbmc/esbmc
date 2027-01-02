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
  pthread_cancel(id);
  __ESBMC_atomic_begin();
  a = 1;
  pthread_testcancel();
  b = 1;
  __ESBMC_atomic_end();
  return 0;
}
