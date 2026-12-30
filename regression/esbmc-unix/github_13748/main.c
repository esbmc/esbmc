#include <pthread.h>

int d[2] = {0, 0};
int first = 1;
int out;

/* Reads d[0] only, so the write of d[1] does not race. */
static void *worker(void *arg)
{
  out = first ? d[0] : d[1];
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  d[1] = 1;
  pthread_join(t, 0);
  return 0;
}
