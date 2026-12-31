/* #10990: two threads update x under different elements of a heap mutex
   array whose size is not a constant. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
pthread_mutex_t *ms;
int x;
int nondet_int();
void *t(void *arg)
{
  long i = (long)arg;
  pthread_mutex_lock(&ms[i]);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&ms[i]);
  return 0;
}
void *u(void *arg)
{
  long i = (long)arg + 1;
  pthread_mutex_lock(&ms[i]);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&ms[i]);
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
  long j = nondet_int();
  if (j < 0 || j >= n - 1)
    return 0;
  pthread_mutex_init(&ms[j], 0);
  pthread_mutex_init(&ms[j + 1], 0);
  pthread_t a, b;
  pthread_create(&a, 0, t, (void *)j);
  pthread_create(&b, 0, u, (void *)j);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
