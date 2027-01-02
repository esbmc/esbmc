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
  assert(p.a == 3 && p.b == 7);
  p.a = 1;
  return 0;
}

int main(void)
{
  pthread_t t1, t2;
  p.b = 9;
  pthread_create(&t1, 0, worker, 0);
  pthread_create(&t2, 0, worker, 0);
  pthread_join(t1, 0);
  pthread_join(t2, 0);
  assert(p.a == 3 && p.b == 9);
  return 0;
}
