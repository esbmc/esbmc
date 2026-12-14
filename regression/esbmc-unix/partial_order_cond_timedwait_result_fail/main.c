/* #10990: with no clock, pthread_cond_timedwait may time out even after a
   signal. */
#include <pthread.h>
#include <assert.h>
#include <time.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
struct timespec ts;
void *t(void *a)
{
  pthread_mutex_lock(&m);
  pthread_cond_signal(&c);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_mutex_lock(&m);
  int r = pthread_cond_timedwait(&c, &m, &ts);
  assert(r == 0);
  pthread_mutex_unlock(&m);
  pthread_join(id, 0);
  return 0;
}
