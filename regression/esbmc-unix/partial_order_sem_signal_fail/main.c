#include <pthread.h>
#include <semaphore.h>
#include <assert.h>
sem_t ready;
int x;
void *t(void *a)
{
  sem_post(&ready);
  x = 1;
  return 0;
}
int main()
{
  pthread_t a;
  sem_init(&ready, 0, 0);
  pthread_create(&a, 0, t, 0);
  sem_wait(&ready);
  assert(x == 1);
  return 0;
}
