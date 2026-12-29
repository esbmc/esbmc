#include <assert.h>
#include <pthread.h>

int x;

void first(void *arg)
{
  x = 1;
}

void second(void *arg)
{
  x = 2;
}

void *worker(void *arg)
{
  pthread_cleanup_push(first, 0);
  pthread_cleanup_push(second, 0);
  pthread_cleanup_pop(1);
  pthread_cleanup_pop(1);
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  assert(x == 2);
  return 0;
}
