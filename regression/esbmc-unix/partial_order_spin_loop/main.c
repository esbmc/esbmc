/* main waits for the producer's flag. Each iteration that sees the flag
 * clear leaves `seen` as it was, so no iteration needs unwinding and the
 * unwinding assertion of --unwind 1 does not fire. */
#include <pthread.h>
#include <assert.h>
int data, ready;
void *producer(void *a)
{
  data = 42;
  ready = 1;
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
