#include <assert.h>
#include <pthread.h>
int x;
void *work(void *arg)
{
  __ESBMC_assume(x == 1);
  x = 2;
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, 0);
  x = 1;
  int r = x;
  assert(r != 2);
}
