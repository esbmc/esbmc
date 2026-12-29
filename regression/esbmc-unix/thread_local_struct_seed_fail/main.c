#include <pthread.h>
#include <assert.h>

struct pair
{
  int a;
  int b;
};

__thread struct pair p = {3, 7};

void *worker(void *arg)
{
  assert(p.a == 0);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  return 0;
}
