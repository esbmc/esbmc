/* #10990: a thread reads a local of main that main writes under a mutex. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  int x = *(int *)arg;
  pthread_mutex_unlock(&m);
  assert(x == 0 || x == 2);
  return 0;
}
int main()
{
  int v = 0;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  pthread_mutex_lock(&m);
  v = 1;
  v = 2;
  pthread_mutex_unlock(&m);
  pthread_join(id, 0);
  return 0;
}
