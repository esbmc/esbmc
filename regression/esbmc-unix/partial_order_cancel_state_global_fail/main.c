/* #10990: the old state a thread stores in a global is a write event, which
 * may come before main's read. */
#include <pthread.h>
#include <assert.h>
int old = 5;
void *t(void *arg)
{
  pthread_setcanceltype(PTHREAD_CANCEL_ASYNCHRONOUS, &old);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  assert(old == 5);
  pthread_join(id, 0);
  return 0;
}
