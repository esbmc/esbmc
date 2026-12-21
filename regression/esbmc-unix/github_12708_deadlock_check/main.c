/* Unlocking a recursive mutex nobody holds is an EPERM return, not a trap. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>

int main(void)
{
  pthread_mutex_t m;
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  assert(pthread_mutex_unlock(&m) == EPERM);
  return 0;
}
