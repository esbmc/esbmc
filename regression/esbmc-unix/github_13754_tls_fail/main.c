#include <pthread.h>

static _Thread_local int value;
static int *cell;

static void *worker(void *arg)
{
  cell = &value;
  return 0;
}

int main(void)
{
  pthread_t t;
  if (pthread_create(&t, 0, worker, 0))
    return 0;
  pthread_join(t, 0);
  *cell = 1;
  return 0;
}
