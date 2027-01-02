/* #10990: the thread may still run, so pthread_detach may return 0. */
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
  int r = pthread_detach(id);
  assert(r == ESRCH);
  return 0;
}
