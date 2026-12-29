#include <assert.h>
#include <pthread.h>
struct counter
{
  pthread_mutex_t m;
  int n;
};
struct counter c = {PTHREAD_MUTEX_INITIALIZER, 0};
struct counter d = {PTHREAD_MUTEX_INITIALIZER, 0};
struct counter *pc;
void *t(void *arg)
{
  pthread_mutex_lock(&pc->m);
  int v = c.n;
  c.n = v + 1;
  pthread_mutex_unlock(&pc->m);
  return 0;
}
int main()
{
  pthread_t a, b;
  pc = &c;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  pc = &d;
  pthread_create(&b, 0, t, 0);
  pthread_mutex_lock(&c.m);
  int v = c.n;
  c.n = v + 1;
  pthread_mutex_unlock(&c.m);
  pthread_join(b, 0);
  assert(c.n == 3);
  return 0;
}
