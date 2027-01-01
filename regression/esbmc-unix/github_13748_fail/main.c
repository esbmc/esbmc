#include <pthread.h>

int d[4];

static void *worker(void *arg)
{
  d[2] = d[0];
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  d[0] = 1;
  pthread_join(t, 0);
  return 0;
}
