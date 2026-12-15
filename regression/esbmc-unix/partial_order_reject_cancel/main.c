/* #10990: a cancellation request is still outside --partial-order's scope. */
#include <pthread.h>
void *t(void *arg)
{
  pthread_testcancel();
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_cancel(id);
  pthread_join(id, 0);
  return 0;
}
