// #13482: --smt-thread-guard must not ask the solver about constant-false
// guards; the verdict stays SUCCESSFUL.
#include <pthread.h>

int g, h;

void *t(void *arg)
{
  g = 1;
  return 0;
}

int main(void)
{
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  for (int i = 0; i < 2; i++)
    h = 1;
  pthread_join(p, 0);
  __ESBMC_assert(h == 1, "h is 1");
  return 0;
}
