/* #10990: a thread detaches one that symex runs before it. The result is 0
   unless that thread has written x, which it does before it ends. */
#include <pthread.h>
#include <assert.h>
#include <errno.h>
pthread_t first;
int x;
void *t1(void *arg)
{
  x = 1;
  return 0;
}
void *t2(void *arg)
{
  int r = pthread_detach(first);
  assert(r == 0 || (r == ESRCH && x == 1));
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
