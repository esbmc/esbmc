#include <pthread.h>
int x;
pthread_mutex_t m1, m2, g;
void work(pthread_mutex_t *p)
{
  pthread_mutex_lock(p);
  pthread_mutex_lock(&g);
  x++;
  pthread_mutex_unlock(&g);
  pthread_mutex_unlock(p);
}
void *t(void *a)
{
  work(&m1);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  work(&m2);
  return 0;
}
