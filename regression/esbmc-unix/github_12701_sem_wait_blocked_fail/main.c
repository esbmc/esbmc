/* #12701: a cancellation from another thread ends a thread that sem_wait
 * would block forever. */
#include <assert.h>
#include <pthread.h>
#include <semaphore.h>

sem_t sem;

void *waiter(void *arg)
{
  sem_wait(&sem);
  return 0;
}

int main(void)
{
  pthread_t t;
  void *result = 0;
  sem_init(&sem, 0, 0);
  pthread_create(&t, 0, waiter, 0);
  pthread_cancel(t);
  pthread_join(t, &result);
  assert(result != PTHREAD_CANCELED);
  return 0;
}
