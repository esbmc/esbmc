#include <pthread.h>
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  pthread_rwlock_wrlock(&rw);
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  pthread_rwlock_unlock(&rw);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_mutex_lock(&m);
  if (pthread_rwlock_tryrdlock(&rw) == 0)
    pthread_rwlock_unlock(&rw);
  if (pthread_rwlock_trywrlock(&rw) == 0)
    pthread_rwlock_unlock(&rw);
  pthread_mutex_unlock(&m);
  pthread_join(id, 0);
  return 0;
}
