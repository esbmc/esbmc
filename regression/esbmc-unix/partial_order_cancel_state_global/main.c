/* #10990: the old state a thread stores in a global is a write event. */
#include <pthread.h>
#include <assert.h>
int old = 5;
void *t(void *arg)
{
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(old == PTHREAD_CANCEL_ENABLE);
  return 0;
}
