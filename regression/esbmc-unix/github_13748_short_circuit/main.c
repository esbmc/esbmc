#include <pthread.h>

int d[4];
int ready = 1;

/* ready is set, so d[0] is not read. */
static void *worker(void *arg)
{
  d[2] = ready || d[0];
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
