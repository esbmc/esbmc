#include <assert.h>
#include <pthread.h>

int g, h;
struct S
{
  int n;
  int *p;
} s[2] = {{0, &g}, {0, &g}};

int nondet_int();

void *t(void *arg)
{
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  s[k].p = &h;
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  struct S *q = &s[1];
  *q->p = 1;
  pthread_join(id, 0);
  assert(g == 1 || h == 1);
  return 0;
}
