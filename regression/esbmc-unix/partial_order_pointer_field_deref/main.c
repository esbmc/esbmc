#include <assert.h>
#include <pthread.h>

int g, h;
struct S
{
  int *p;
  int n;
} s;

void init(struct S *c, int *v)
{
  c->p = v;
}

void *t(void *arg)
{
  init(&s, &h);
  return 0;
}

int main()
{
  init(&s, &g);
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  struct S *q = &s;
  *q->p = 1;
  pthread_join(id, 0);
  assert(g == 1 || h == 1);
  return 0;
}
