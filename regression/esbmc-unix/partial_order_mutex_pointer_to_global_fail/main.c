#include <assert.h>
#include <pthread.h>
int g;
pthread_mutex_t m1 = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t m2 = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t *mp = &m1;
void *t(void *arg)
{
  pthread_mutex_lock(mp);
  int v = g;
  g = v + 1;
  pthread_mutex_unlock(mp);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  mp = &m2;
  pthread_mutex_lock(&m1);
  int v = g;
  g = v + 1;
  pthread_mutex_unlock(&m1);
  pthread_join(a, 0);
  assert(g == 2);
  return 0;
}
