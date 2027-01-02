/* No idle iteration reads `hint`, and the last one does so after the write. */
#include <pthread.h>

_Atomic int started, ready;
int hint;

void *producer(void *arg)
{
  while (started == 0)
    ;
  hint = 1;
  ready = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  int seen = 0, h = 0;
  pthread_create(&t, 0, producer, 0);
  started = 1;
  while (seen == 0)
  {
    seen = ready;
    if (seen)
      h = hint;
  }
  pthread_join(t, 0);
  return 0;
}
