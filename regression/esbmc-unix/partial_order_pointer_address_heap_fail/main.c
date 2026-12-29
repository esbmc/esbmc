#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *A;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void publish(int *n, int **slot)
{
  *slot = n;
}
void *t(void *arg)
{
  int *n = malloc(sizeof(int));
  *n = 7;
  pthread_mutex_lock(&m);
  publish(n, &A);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&m);
  if (A)
    assert(*A != 7);
  pthread_mutex_unlock(&m);
  return 0;
}
