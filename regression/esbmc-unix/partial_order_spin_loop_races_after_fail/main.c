/* main reads `data` only after the wait, so the race is past the loop. */
#include <pthread.h>

_Atomic int ready;
int data;

void *producer(void *arg)
{
  ready = 1;
  data = 1;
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
