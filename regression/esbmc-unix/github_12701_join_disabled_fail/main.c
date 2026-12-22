/* #12701: pthread_join is a cancellation point (POSIX XSH 2.9.5). With
 * cancellation disabled the joiner goes on. */
#include <assert.h>
#include <pthread.h>
#include <time.h>

pthread_t t2;
int joined;

void *sleeper(void *arg)
{
  struct timespec ts = {0, 200000000};
  nanosleep(&ts, 0); /* a native join blocks */
  return 0;
}

void *joiner(void *arg)
{
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, 0);
  pthread_cancel(pthread_self());
  pthread_join(t2, 0);
  joined = 1;
  return 0;
}

int main(void)
{
  pthread_t t1;
  void *result = 0;
  pthread_create(&t2, 0, sleeper, 0);
  pthread_create(&t1, 0, joiner, 0);
  pthread_join(t1, &result);
  assert(!joined);
  return 0;
}
