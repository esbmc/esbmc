// #13749: the byte-wise read of w happens before main writes w.
#include <pthread.h>

unsigned w;
int y;

void *worker(void *arg)
{
  y = *(unsigned char *)&w;
  return arg;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  w = 1;
  return 0;
}
