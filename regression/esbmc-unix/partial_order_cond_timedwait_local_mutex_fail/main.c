#include <assert.h>
#include <pthread.h>
#include <time.h>
struct timespec ts;
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&m);
  pthread_cond_timedwait(&c, &m, &ts);
  pthread_mutex_unlock(&m);
  pthread_mutex_lock(&m);
  assert(0);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  return 0;
}
