#include <pthread.h>
pthread_barrier_t b;
int x;
void *t(void *a)
{
  x = 1;
  pthread_barrier_wait(&b);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_barrier_init(&b, 0, 2);
  pthread_create(&a, 0, t, 0);
  pthread_barrier_wait(&b);
  int v = x;
  pthread_join(a, 0);
  return v;
}
