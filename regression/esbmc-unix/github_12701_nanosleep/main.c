/* #12701: nanosleep is a cancellation point (POSIX XSH 2.9.5). */
#include <assert.h>
#include <pthread.h>
#include <time.h>

void *waiter(void *arg)
{
  struct timespec ts = {0, 1};
  pthread_cancel(pthread_self());
  nanosleep(&ts, 0);
  return 0;
}

int main(void)
{
  pthread_t t;
  void *result = 0;
  pthread_create(&t, 0, waiter, 0);
  pthread_join(t, &result);
  assert(result == PTHREAD_CANCELED);
  return 0;
}
