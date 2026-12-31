#include <assert.h>
#include <pthread.h>

pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t c = PTHREAD_COND_INITIALIZER;
int woken;

void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_cond_wait(&c, &m);
  woken = 1;
  pthread_mutex_unlock(&m);
  return 0;
}

int main()
{
  pthread_t id;
  void *result;
  pthread_create(&id, 0, t, 0);
  pthread_cancel(id);
  pthread_join(id, &result);
  pthread_mutex_lock(&m);
  assert(woken == 1 || result == PTHREAD_CANCELED);
  pthread_mutex_unlock(&m);
  return 0;
}
