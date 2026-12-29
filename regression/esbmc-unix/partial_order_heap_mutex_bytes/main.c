/* #10990: a heap mutex allocated through a void * wrapper is a byte array. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
pthread_mutex_t *m;
int x;
void *safe_malloc(unsigned long n)
{
  void *p = malloc(n);
  if (!p)
    abort();
  return p;
}
void *t(void *a)
{
  pthread_mutex_lock(m);
  x = x + 1;
  pthread_mutex_unlock(m);
  return 0;
}
int main()
{
  m = (pthread_mutex_t *)safe_malloc(sizeof(pthread_mutex_t));
  if (!m)
    return 0;
  pthread_mutex_init(m, 0);
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
