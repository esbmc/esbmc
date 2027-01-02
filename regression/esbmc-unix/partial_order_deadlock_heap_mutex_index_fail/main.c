/* #10990, --deadlock-check: two threads lock two elements of a heap mutex
   array whose size is not a constant, in opposite orders. */
#include <pthread.h>
#include <stdlib.h>
pthread_mutex_t *ms;
int nondet_int();
void *t(void *arg)
{
  long i = (long)arg;
  pthread_mutex_lock(&ms[i]);
  pthread_mutex_lock(&ms[i + 1]);
  pthread_mutex_unlock(&ms[i + 1]);
  pthread_mutex_unlock(&ms[i]);
  return 0;
}
void *u(void *arg)
{
  long i = (long)arg;
  pthread_mutex_lock(&ms[i + 1]);
  pthread_mutex_lock(&ms[i]);
  pthread_mutex_unlock(&ms[i]);
  pthread_mutex_unlock(&ms[i + 1]);
  return 0;
}
int main()
{
  int n = nondet_int();
  if (n < 2 || n > 4)
    return 0;
  ms = malloc(n * sizeof(pthread_mutex_t));
  if (!ms)
    return 0;
  long j = 0;
  pthread_mutex_init(&ms[j], 0);
  pthread_mutex_init(&ms[j + 1], 0);
  pthread_t a, b;
  pthread_create(&a, 0, t, (void *)j);
  pthread_create(&b, 0, u, (void *)j);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
