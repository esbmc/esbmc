/* The producer sets the flag before the data, so main may read the data
 * before it is written. */
#include <pthread.h>
#include <assert.h>
int data, ready;
void *producer(void *a)
{
  ready = 1;
  data = 42;
  return 0;
}
int main()
{
  pthread_t t;
  pthread_create(&t, 0, producer, 0);
  int seen = 0;
  while (ready == 0)
    seen = ready;
  assert(data == 42);
  return 0;
}
