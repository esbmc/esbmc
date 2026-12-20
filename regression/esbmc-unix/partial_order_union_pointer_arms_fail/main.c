#include <pthread.h>
int a, b;
struct inner
{
  int *q;
  int n;
};
struct alt
{
  int *r;
  int m;
};
union lock
{
  struct inner in;
  struct alt alt;
};
struct dev
{
  union lock l;
  int x;
} d = {{{&a, 0}}};
void *t(void *arg)
{
  d.l.alt.r = &b;
  return 0;
}
int main()
{
  pthread_t th;
  pthread_create(&th, 0, t, 0);
  *d.l.in.q = 1;
  pthread_join(th, 0);
  __ESBMC_assert(a == 1, "a write through one arm is not seen by the other");
  return 0;
}
