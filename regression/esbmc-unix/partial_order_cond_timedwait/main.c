/* #10990: pthread_cond_timedwait takes its mutex back before it returns,
   whether it times out or not, so t cannot write x between main's write and
   its assertion. */
#include <pthread.h>
#include <assert.h>
#include <errno.h>
#include <time.h>
int x;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
struct timespec ts;
void *t(void *a)
{
  pthread_mutex_lock(&m);
  x = 2;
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
  assert(r == 0 || r == ETIMEDOUT);
  x = 1;
  assert(x == 1);
  pthread_mutex_unlock(&m);
  pthread_join(id, 0);
  return 0;
}
