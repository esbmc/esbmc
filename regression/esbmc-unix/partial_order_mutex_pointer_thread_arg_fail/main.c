#include <assert.h>
#include <pthread.h>
struct counter
{
  pthread_mutex_t m;
  int n;
};
int x;
void *t(void *arg)
{
  struct counter *c = arg;
  pthread_mutex_lock(&c->m);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&c->m);
  return 0;
}
int main()
{
  struct counter c1 = {PTHREAD_MUTEX_INITIALIZER, 0};
  struct counter c2 = {PTHREAD_MUTEX_INITIALIZER, 0};
  pthread_t a, b;
  pthread_create(&a, 0, t, &c1);
  pthread_create(&b, 0, t, &c2);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
