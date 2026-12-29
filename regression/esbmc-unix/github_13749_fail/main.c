// #13749: worker increments main's instance of slot through its argument,
// which races with main's own increment.
#include <pthread.h>

static _Thread_local int slot;

void *worker(void *arg)
{
  ++*(int *)arg;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, &slot);
  ++slot;
  pthread_join(t, 0);
  return 0;
}
