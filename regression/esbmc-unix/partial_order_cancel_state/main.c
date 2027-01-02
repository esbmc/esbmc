/* #10990: each thread has its own cancellation state and type. */
#include <pthread.h>
#include <assert.h>
int x;
void *t(void *arg)
{
  int old;
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old);
  assert(old == PTHREAD_CANCEL_ENABLE);
  pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, &old);
  assert(old == PTHREAD_CANCEL_DEFERRED);
  pthread_testcancel();
  x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  int old;
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old);
  pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, &old);
  pthread_create(&id, 0, t, 0);
  pthread_testcancel();
  pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, &old);
  assert(old == PTHREAD_CANCEL_DISABLE);
  pthread_join(id, 0);
  assert(x == 1);
  return 0;
}
