#include <assert.h>
#include <pthread.h>

static _Thread_local int value = 3;
static int *mine;

static void *worker(void *arg)
{
  int *shared = arg;
  value = 7;
  assert(*mine == 3);
  *mine = 4;
  *shared = value;
  return 0;
}

int main(void)
{
  pthread_t t;
  int result = 0;
  mine = &value;
  if (pthread_create(&t, 0, worker, &result))
    return 0;
  pthread_join(t, 0);
  assert(*mine == 4 && result == 7);
  return 0;
}
