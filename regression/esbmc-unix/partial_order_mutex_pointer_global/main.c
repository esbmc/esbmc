#include <assert.h>
#include <pthread.h>
struct counter
{
  pthread_mutex_t m;
  int n;
};
struct counter c = {PTHREAD_MUTEX_INITIALIZER, 0};
struct counter *pc;
void *t(void *arg)
{
  pthread_mutex_lock(&pc->m);
  int v = pc->n;
  pc->n = v + 1;
  pthread_mutex_unlock(&pc->m);
  return 0;
}
int main()
{
  pc = &c;
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(c.n == 2);
  return 0;
}
