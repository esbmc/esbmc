#include <pthread.h>
#include <semaphore.h>
sem_t s;
int x;
void *t(void *a)
{
  x = 1;
  sem_post(&s);
  return 0;
}
int main()
{
  pthread_t a;
  sem_init(&s, 0, 0);
  pthread_create(&a, 0, t, 0);
  sem_wait(&s);
  int v = x;
  pthread_join(a, 0);
  return v;
}
