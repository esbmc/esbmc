/* #10990: each thread gets a different heap mutex as its argument. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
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
  pthread_mutex_t *m = (pthread_mutex_t *)a;
  pthread_mutex_lock(m);
  int y = x;
  x = y + 1;
  pthread_mutex_unlock(m);
  return 0;
}
int main()
{
  pthread_mutex_t *m = safe_malloc(sizeof(pthread_mutex_t));
  pthread_mutex_t *n = safe_malloc(sizeof(pthread_mutex_t));
  pthread_mutex_init(m, 0);
  pthread_mutex_init(n, 0);
  pthread_t a, b;
  pthread_create(&a, 0, t, m);
  pthread_create(&b, 0, t, n);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
