#include <pthread.h>
#include <semaphore.h>
sem_t s;
int count;
void *t(void *a)
{
  sem_wait(&s);
  count = count + 1;
  sem_post(&s);
  return 0;
}
void *u(void *a)
{
  count = count + 1;
  return 0;
}
int main()
{
  pthread_t a, b;
  sem_init(&s, 0, 1);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, u, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return count;
}
