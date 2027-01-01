// #14403: --sv-comp picks its strategy once the forward condition has already
// dropped the assertions, so it must not answer SUCCESSFUL here.
#include <pthread.h>

int x;

void *set(void *arg)
{
  x = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, set, 0);
  pthread_join(t, 0);
  __ESBMC_assert(x != 1, "x is not 1");
  return 0;
}
