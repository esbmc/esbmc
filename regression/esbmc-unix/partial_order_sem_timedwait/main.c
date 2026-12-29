/* #10990: sem_timedwait succeeds on a semaphore of 0 only after a post. */
#include <pthread.h>
#include <semaphore.h>
#include <assert.h>
#include <time.h>
sem_t s;
int x;
struct timespec ts;
void *t(void *a)
{
  x = 1;
  sem_post(&s);
  return 0;
}
int main()
{
  pthread_t id;
  sem_init(&s, 0, 0);
  pthread_create(&id, 0, t, 0);
  if (sem_timedwait(&s, &ts) == 0)
    assert(x == 1);
  pthread_join(id, 0);
  return 0;
}
