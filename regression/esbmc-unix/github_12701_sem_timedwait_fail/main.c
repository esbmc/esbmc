/* #12701: sem_timedwait is a cancellation point (POSIX XSH 2.9.5). */
#include <assert.h>
#include <pthread.h>
#include <semaphore.h>

sem_t sem;

void *waiter(void *arg)
{
  struct timespec ts = {0, 0};
  pthread_cancel(pthread_self());
  sem_timedwait(&sem, &ts);
  return 0;
}

int main(void)
{
  pthread_t t;
  void *result = 0;
  sem_init(&sem, 0, 0);
  pthread_create(&t, 0, waiter, 0);
  pthread_join(t, &result);
  assert(result != PTHREAD_CANCELED);
  return 0;
}
