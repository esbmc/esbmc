/* #12701: an init_routine that returns is not run again, even if its
 * thread has a cancellation pending. */
#include <assert.h>
#include <pthread.h>

pthread_once_t once = PTHREAD_ONCE_INIT;
int initialised;

void first_init(void)
{
  pthread_cancel(pthread_self());
}

void second_init(void)
{
  initialised = 1;
}

void *thread(void *arg)
{
  pthread_once(&once, first_init);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, thread, 0);
  pthread_join(t, 0);
  pthread_once(&once, second_init);
  assert(!initialised);
  return 0;
}
