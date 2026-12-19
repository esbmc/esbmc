#include <pthread.h>
int a, b;
pthread_mutex_t m;
union u
{
  int *p;
  long v;
} g = {&a};
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  g.p = &b;
  pthread_mutex_unlock(&m);
  pthread_mutex_lock(&m);
  b = 2;
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t th;
  pthread_create(&th, 0, t, 0);
  pthread_mutex_lock(&m);
  *g.p = 1;
  pthread_mutex_unlock(&m);
  pthread_join(th, 0);
  return 0;
}
