#include <assert.h>
#include <pthread.h>
#include <errno.h>
int main(void)
{
  pthread_mutexattr_t a;
  pthread_mutex_t m;
  int i;

  pthread_mutexattr_init(&a);
  pthread_mutexattr_getpshared(&a, &i);
  assert(i == PTHREAD_PROCESS_PRIVATE);
  pthread_mutexattr_getprotocol(&a, &i);
  assert(i == 0);

  assert(pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE) == 0);
  assert(pthread_mutexattr_setpshared(&a, PTHREAD_PROCESS_SHARED) == 0);
  assert(pthread_mutexattr_setpshared(&a, 5) == EINVAL);
  assert(pthread_mutexattr_setprotocol(&a, 2) == 0);
  assert(pthread_mutexattr_setprotocol(&a, 3) == EINVAL);
  assert(pthread_mutexattr_setprioceiling(&a, 40) == 0);
  assert(pthread_mutexattr_setprioceiling(&a, 1000) == EINVAL);
  assert(pthread_mutexattr_setrobust(&a, 1) == 0);
  assert(pthread_mutexattr_setrobust(&a, 2) == EINVAL);

  // each setting leaves the others as they were
  pthread_mutexattr_gettype(&a, &i);
  assert(i == PTHREAD_MUTEX_RECURSIVE);
  pthread_mutexattr_getpshared(&a, &i);
  assert(i == PTHREAD_PROCESS_SHARED);
  pthread_mutexattr_getprotocol(&a, &i);
  assert(i == 2);
  pthread_mutexattr_getprioceiling(&a, &i);
  assert(i == 40);
  pthread_mutexattr_getrobust(&a, &i);
  assert(i == 1);

  // the mutex is still a recursive one
  pthread_mutex_init(&m, &a);
  assert(pthread_mutex_lock(&m) == 0);
  assert(pthread_mutex_lock(&m) == 0);
  assert(pthread_mutex_unlock(&m) == 0);
  assert(pthread_mutex_unlock(&m) == 0);
}
