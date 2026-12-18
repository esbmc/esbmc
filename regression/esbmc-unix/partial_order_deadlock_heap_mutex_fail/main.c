/* #10990: main locks two heap mutexes in the opposite order to the thread. */
#include <pthread.h>
#include <stdlib.h>
void *safe_malloc(unsigned long n)
{
  void *p = malloc(n);
  if (!p)
    abort();
  return p;
}
pthread_mutex_t *m, *n;
int x;
void *t(void *arg)
{
  pthread_mutex_lock(m);
  pthread_mutex_lock(n);
  x = x + 1;
  pthread_mutex_unlock(n);
  pthread_mutex_unlock(m);
  return 0;
}
int main()
{
  m = safe_malloc(sizeof(pthread_mutex_t));
  n = safe_malloc(sizeof(pthread_mutex_t));
  pthread_mutex_init(m, 0);
  pthread_mutex_init(n, 0);
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(n);
  pthread_mutex_lock(m);
  x = x + 1;
  pthread_mutex_unlock(m);
  pthread_mutex_unlock(n);
  pthread_join(a, 0);
  return 0;
}
