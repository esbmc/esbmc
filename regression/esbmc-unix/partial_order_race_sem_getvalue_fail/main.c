#include <pthread.h>
#include <semaphore.h>
sem_t s;
int seen;
void *t(void *a)
{
  sem_getvalue(&s, &seen);
  return 0;
}
int main()
{
  pthread_t a;
  sem_init(&s, 0, 1);
  pthread_create(&a, 0, t, 0);
  int v = seen;
  pthread_join(a, 0);
  return v;
}
