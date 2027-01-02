#include <pthread.h>

/* Each loop ends on its own, but together they can run forever. */
unsigned x = 8;

void *worker(void *arg)
{
  while (x < 8)
    x++;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  while (x > 0)
    x--;
  return 0;
}
