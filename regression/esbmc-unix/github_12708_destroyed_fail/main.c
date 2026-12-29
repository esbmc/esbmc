/* #12708: refusing an unlock must not hide what follows the (undefined) unlock
 * of a destroyed recursive mutex. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>

pthread_mutex_t m;

int main(void)
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  int rc = pthread_mutex_unlock(&m);
  assert(rc == EPERM);
  pthread_mutex_destroy(&m);
  pthread_mutex_unlock(&m);
  pthread_mutex_lock(&m);
  assert(!"reached");
  return 0;
}
