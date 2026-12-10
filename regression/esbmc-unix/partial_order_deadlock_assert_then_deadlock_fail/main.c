/* With --deadlock-check, the assertion is reached in a run where t never
   finishes. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *a)
{
  pthread_mutex_lock(&m);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&m);
  assert(0);
  return 0;
}
