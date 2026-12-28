// #13748: the read of d[0] in the statement that writes d[2] races with the
// write of d[0] in main.
#include <pthread.h>

int d[4];

void *worker(void *arg)
{
  d[2] = d[0];
  return arg;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  d[0] = 1;
  pthread_join(t, 0);
  return 0;
}
