/* Each iteration changes the counter, so none is dropped: the loop keeps its
 * unwinding assertion, which fails at --unwind 1. */
#include <pthread.h>
int ready;
void *producer(void *a)
{
  ready = 1;
  return 0;
}
int main()
{
  pthread_t t;
  pthread_create(&t, 0, producer, 0);
  int n = 0;
  while (ready == 0)
    n++;
  return 0;
}
