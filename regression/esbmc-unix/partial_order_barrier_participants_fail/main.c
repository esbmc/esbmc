#include <pthread.h>
#include <assert.h>
pthread_barrier_t b;
void *t(void *a)
{
  pthread_barrier_wait(&b);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_barrier_init(&b, 0, 2);
  pthread_create(&a, 0, t, 0);
  pthread_barrier_wait(&b);
  assert(0);
  return 0;
}
