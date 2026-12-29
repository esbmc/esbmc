#include <pthread.h>
#include <assert.h>
int nondet_int(void);
pthread_t id[2];
void *worker(void *arg)
{
  return (void *)42;
}
int main()
{
  void *r = 0;
  int k = nondet_int() & 1;
  pthread_create(&id[0], 0, worker, 0);
  pthread_create(&id[1], 0, worker, 0);
  pthread_join(id[k], &r);
  if (nondet_int())
    pthread_join(id[1 - k], &r);
  assert(r != (void *)42);
  return 0;
}
