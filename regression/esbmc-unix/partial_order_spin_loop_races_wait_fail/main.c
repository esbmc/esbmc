/* The wait reads `ready` while the producer writes it. */
#include <pthread.h>

int ready;
int data;

void *producer(void *arg)
{
  data = 1;
  ready = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  int seen = 0;
  pthread_create(&t, 0, producer, 0);
  while (seen == 0)
    seen = ready;
  int d = data;
  pthread_join(t, 0);
  return 0;
}
