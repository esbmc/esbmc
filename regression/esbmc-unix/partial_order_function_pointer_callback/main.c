#include <assert.h>
#include <pthread.h>

int x;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;

void with_lock(void (*callback)(void))
{
  pthread_mutex_lock(&m);
  callback();
  pthread_mutex_unlock(&m);
}

void increment(void)
{
  x = x + 1;
}

void *worker(void *arg)
{
  with_lock(increment);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  with_lock(increment);
  pthread_join(t, 0);
  assert(x == 2);
  return 0;
}
