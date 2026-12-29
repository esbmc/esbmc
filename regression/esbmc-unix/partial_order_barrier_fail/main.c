#include <pthread.h>
#include <assert.h>
pthread_barrier_t b;
int x, y;
void *t(void *a)
{
  x = 1;
  pthread_barrier_wait(&b);
  assert(y == 1);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_barrierattr_t attr;
  pthread_barrierattr_init(&attr);
  pthread_barrier_init(&b, &attr, 2);
  pthread_barrierattr_destroy(&attr);
  pthread_create(&a, 0, t, 0);
  pthread_barrier_wait(&b);
  y = 1;
  assert(x == 1);
  pthread_join(a, 0);
  pthread_barrier_destroy(&b);
  return 0;
}
