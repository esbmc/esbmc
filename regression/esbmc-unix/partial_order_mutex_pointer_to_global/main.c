#include <assert.h>
#include <pthread.h>
int g;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t *mp = &m;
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
  pthread_mutex_lock(mp);
  int v = g;
  g = v + 1;
  pthread_mutex_unlock(mp);
  pthread_join(a, 0);
  assert(g == 2);
  return 0;
}
