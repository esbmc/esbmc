/* #10990: a thread detaches one that symex runs before it, which may still
   run, so pthread_detach may return 0. */
#include <pthread.h>
#include <assert.h>
#include <errno.h>
pthread_t first;
void *t1(void *arg)
{
  return 0;
}
void *t2(void *arg)
{
  int r = pthread_detach(first);
  assert(r == ESRCH);
  return 0;
}
int main()
{
  pthread_t second;
  pthread_create(&first, 0, t1, 0);
  pthread_create(&second, 0, t2, 0);
  pthread_join(second, 0);
  return 0;
}
