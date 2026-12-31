#include <assert.h>
#include <pthread.h>

int nondet_int(void);
int g;

void *work(void *arg)
{
  g = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, 0);
  if (nondet_int())
    pthread_exit(0);
  assert(g == 0);
}
