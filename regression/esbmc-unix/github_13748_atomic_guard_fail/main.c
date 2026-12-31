#include <pthread.h>

_Atomic int c = 1;
int x, out;

/* c can change between the check and the condition without being a race. */
static void *worker(void *arg)
{
  if (c && x)
    out = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  c = 0;
  x = 1;
  pthread_join(t, 0);
  return 0;
}
