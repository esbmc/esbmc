#include <assert.h>
#include <pthread.h>
__thread pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_lock(&m);
  assert(0);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_mutex_lock(&m);
  pthread_create(&a, 0, t, 0);
  return 0;
}
