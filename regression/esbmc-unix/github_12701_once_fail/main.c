/* #12701: a cancelled init_routine leaves once_control as if
 * pthread_once was never called, so main runs second_init. */
#include <assert.h>
#include <pthread.h>

pthread_once_t once = PTHREAD_ONCE_INIT;
int initialised;

void first_init(void)
{
  pthread_cancel(pthread_self());
  pthread_testcancel();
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
