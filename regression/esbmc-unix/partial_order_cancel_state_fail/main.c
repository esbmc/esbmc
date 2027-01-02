/* #10990: a thread does not see its spawner's cancellation state. */
#include <pthread.h>
#include <assert.h>
int x;
void *t(void *arg)
{
  int old;
  pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, &old);
  assert(old == PTHREAD_CANCEL_DISABLE);
  x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  int old;
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old);
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
