// #13749: the byte-wise read of w races with the write of w in main.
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
  w = 1;
  pthread_join(t, 0);
  return 0;
}
