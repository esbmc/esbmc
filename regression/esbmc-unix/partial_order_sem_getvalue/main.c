#include <pthread.h>
#include <semaphore.h>
#include <assert.h>
sem_t s;
int seen;
void *poster(void *a)
{
  sem_post(&s);
  return 0;
}
void *reader(void *a)
{
  sem_getvalue(&s, &seen);
  return 0;
}
int main()
{
  pthread_t a, b;
  sem_init(&s, 0, 0);
  pthread_create(&a, 0, poster, 0);
  pthread_create(&b, 0, reader, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  int v;
  sem_getvalue(&s, &v);
  assert(v == 1);
  assert(seen == 0 || seen == 1);
  return 0;
}
