#include <pthread.h>
#include <assert.h>
pthread_barrier_t b;
int y;
void *t(void *a)
{
  pthread_barrier_wait(&b);
  pthread_barrier_wait(&b);
  assert(y == 2);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_barrier_init(&b, 0, 2);
  pthread_create(&a, 0, t, 0);
  y = 1;
  pthread_barrier_wait(&b);
  y = 2;
  pthread_barrier_wait(&b);
  pthread_join(a, 0);
  return 0;
}
