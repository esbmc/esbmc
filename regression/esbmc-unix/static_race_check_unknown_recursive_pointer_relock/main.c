#include <pthread.h>
int x;
pthread_mutex_t m1, m2;
void f(pthread_mutex_t *p, int n)
{
  if (n)
  {
    f(&m2, 0);
    pthread_mutex_unlock(p);
  }
  pthread_mutex_lock(p);
}
void *holder(void *a)
{
  pthread_mutex_lock(&m1);
  x = 1;
  x = 2;
  pthread_mutex_unlock(&m1);
  return 0;
}
void *breaker(void *a)
{
  f(&m1, 1);
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, holder, 0);
  pthread_create(&b, 0, breaker, 0);
  pthread_mutex_lock(&m1);
  x = 3;
  pthread_mutex_unlock(&m1);
  return 0;
}
