// #13748: the read of d[0] and the write of d[2] in one statement are checked
// as two accesses, so the read is not flagged as a write of d[0].
#include <pthread.h>

int d[4];
int ext(int);

void *worker(void *arg)
{
  d[2] = ext(d[0]);
  return arg;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  int k = d[0];
  d[1] = k;
  pthread_join(t, 0);
  return 0;
}
