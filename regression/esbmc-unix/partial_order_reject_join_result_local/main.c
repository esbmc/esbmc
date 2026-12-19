#include <assert.h>
#include <pthread.h>
void *worker(void *arg)
{
  int local = 5;
  return &local;
}
int main()
{
  pthread_t t;
  int *r;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, (void **)&r);
  assert(r != 0);
  return 0;
}
