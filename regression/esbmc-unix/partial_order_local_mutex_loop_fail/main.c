#include <assert.h>
#include <pthread.h>
int x;
void *t(void *arg)
{
  for (int i = 0; i < 2; ++i)
  {
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&m);
    x = x + 1;
  }
  assert(x != 2);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  return 0;
}
