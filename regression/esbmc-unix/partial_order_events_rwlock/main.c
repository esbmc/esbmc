/* #10990: under --partial-order --program-only a read lock is an RDLOCK
   event and a write lock a LOCK event on their rwlock. */
#include <pthread.h>
int x;
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
int main()
{
  pthread_rwlock_rdlock(&rw);
  int v = x;
  pthread_rwlock_unlock(&rw);
  pthread_rwlock_wrlock(&rw);
  x = v + 1;
  pthread_rwlock_unlock(&rw);
  return 0;
}
