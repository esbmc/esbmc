#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t2(void *a)
{
  return 0;
}
void *t1(void *a)
{
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_join(a, 0);
  pthread_mutex_lock(&m);
  pthread_create(&b, 0, t2, 0);
  return 0;
}
