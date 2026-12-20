#include <pthread.h>
int a, b;
union u
{
  int *p;
  long v;
} g = {&a};
void *t(void *arg)
{
  g.p = &b;
  return 0;
}
int main()
{
  pthread_t th;
  pthread_create(&th, 0, t, 0);
  *g.p = 1;
  pthread_join(th, 0);
  __ESBMC_assert(a + b == 1, "main writes through one of the pointers");
  return 0;
}
