/* #10990: a joined thread has ended, so pthread_detach returns ESRCH. */
#include <pthread.h>
#include <assert.h>
#include <errno.h>
void *t(void *arg)
{
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  int r = pthread_detach(id);
  assert(r == ESRCH);
  return 0;
}
