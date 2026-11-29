#include <pthread.h>
#include <assert.h>
int a, b;
void *worker(void *arg)
{
  a = 5;
  return arg ? (void *)&a : (void *)&b;
}
int main()
{
  pthread_t t;
  int *r;
  pthread_create(&t, 0, worker, (void *)1);
  pthread_join(t, (void **)&r);
  assert(*r == 5);
  return 0;
}
