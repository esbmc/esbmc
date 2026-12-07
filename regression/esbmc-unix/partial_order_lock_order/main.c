/* A thread may release a mutex that main took, and main may take it again. */
#include <assert.h>
#include <pthread.h>

pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;

void *t(void *arg)
{
  x = 1;
  pthread_mutex_unlock(&m);
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_mutex_lock(&m);
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  pthread_mutex_lock(&m);
  assert(x == 1);
  pthread_mutex_unlock(&m);
  return 0;
}
