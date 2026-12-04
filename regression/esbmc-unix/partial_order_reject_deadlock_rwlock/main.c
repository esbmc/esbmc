#include <pthread.h>
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
int main()
{
  pthread_rwlock_rdlock(&rw);
  pthread_rwlock_unlock(&rw);
  return 0;
}
