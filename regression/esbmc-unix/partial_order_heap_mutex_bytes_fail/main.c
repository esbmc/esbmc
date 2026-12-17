/* #10990: two heap mutexes allocated through a void * wrapper are distinct. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
pthread_mutex_t *m;
pthread_mutex_t *n;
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
  pthread_mutex_t *l = a ? n : m;
  pthread_mutex_lock(l);
  int y = x;
  x = y + 1;
  pthread_mutex_unlock(l);
  return 0;
}
int main()
{
  m = (pthread_mutex_t *)safe_malloc(sizeof(pthread_mutex_t));
  if (!m)
    return 0;
  n = (pthread_mutex_t *)safe_malloc(sizeof(pthread_mutex_t));
  if (!n)
    return 0;
  pthread_mutex_init(m, 0);
  pthread_mutex_init(n, 0);
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, (void *)1);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
