// #13749: each thread increments its own instance of slot, so handing &slot
// to the thread does not make these increments race.
#include <pthread.h>

static _Thread_local int slot;

void *worker(void *arg)
{
  ++slot;
  return arg;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, &slot);
  ++slot;
  pthread_join(t, 0);
  return 0;
}
