#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
struct S
{
  pthread_mutex_t m;
  int v;
};
int d;
void *work(void *arg)
{
  struct S *s = arg;
  pthread_mutex_lock(&s->m);
  s->v = 1;
  pthread_mutex_unlock(&s->m);
  pthread_mutex_lock(&s->m);
  s->v = 0;
  pthread_mutex_unlock(&s->m);
  return 0;
}
int main(void)
{
  pthread_t t;
  struct S *s = calloc(1, sizeof *s);
  if (!s)
    return 0;
  pthread_mutex_init(&s->m, 0);
  pthread_create(&t, 0, work, s);
  pthread_mutex_lock(&s->m);
  int r = s->v;
  pthread_mutex_unlock(&s->m);
  d = 1;
  assert(r == 0);
}
