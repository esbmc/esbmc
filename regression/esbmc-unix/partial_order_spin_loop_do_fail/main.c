/* main publishes the flag before the value the consumer checks. */
#include <pthread.h>
#include <assert.h>
int data, ready;
void *consumer(void *a)
{
  do
  {
    assert(ready == 0 || ready == 1);
  } while (ready == 0);
  assert(data == 7);
  return 0;
}
int main()
{
  pthread_t t;
  pthread_create(&t, 0, consumer, 0);
  ready = 1;
  data = 7;
  pthread_join(t, 0);
  return 0;
}
