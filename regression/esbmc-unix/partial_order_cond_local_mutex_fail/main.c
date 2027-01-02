#include <assert.h>
#include <pthread.h>
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  pthread_mutex_lock(&m);
  pthread_cond_wait(&c, &m);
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
