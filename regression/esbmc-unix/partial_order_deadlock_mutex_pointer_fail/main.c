#include <pthread.h>
struct counter
{
  pthread_mutex_t m;
  int n;
};
pthread_mutex_t g = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  struct counter *c = arg;
  pthread_mutex_lock(&c->m);
  pthread_mutex_lock(&g);
  c->n = c->n + 1;
  pthread_mutex_unlock(&g);
  pthread_mutex_unlock(&c->m);
  return 0;
}
int main()
{
  struct counter c = {PTHREAD_MUTEX_INITIALIZER, 0};
  struct counter *p = &c;
  pthread_t a;
  pthread_create(&a, 0, t, &c);
  pthread_mutex_lock(&g);
  pthread_mutex_lock(&p->m);
  p->n = p->n + 1;
  pthread_mutex_unlock(&p->m);
  pthread_mutex_unlock(&g);
  pthread_join(a, 0);
  return 0;
}
