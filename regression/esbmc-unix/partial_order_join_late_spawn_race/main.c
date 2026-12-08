#include <pthread.h>
int g;
pthread_t id;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t3(void *a)
{
  g++;
  return 0;
}
void *t2(void *a)
{
  pthread_create(&id, 0, t3, 0);
  return 0;
}
void *t1(void *a)
{
  pthread_mutex_lock(&m);
  g++;
  pthread_mutex_unlock(&m);
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_mutex_lock(&m);
  pthread_create(&b, 0, t2, 0);
  pthread_join(b, 0);
  pthread_join(id, 0);
  pthread_mutex_unlock(&m);
  pthread_join(a, 0);
  return 0;
}
