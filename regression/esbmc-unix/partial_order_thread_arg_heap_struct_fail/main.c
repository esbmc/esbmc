/* #10990: main may read the heap struct before the second thread adds to
   it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
struct counter
{
  int n;
  int calls;
};
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  struct counter *c = arg;
  pthread_mutex_lock(&m);
  c->n = c->n + 1;
  c->calls = c->calls + 1;
  pthread_mutex_unlock(&m);
  return 0;
}
int main(void)
{
  pthread_t a, b;
  struct counter *c = malloc(sizeof(struct counter));
  if (!c)
    return 0;
  c->n = 0;
  c->calls = 0;
  pthread_create(&a, 0, t, c);
  pthread_create(&b, 0, t, c);
  pthread_join(a, 0);
  assert(c->n == 2 && c->calls == 2);
  return 0;
}
