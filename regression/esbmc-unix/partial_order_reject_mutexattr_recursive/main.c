/* #10990: a LOCK event waits for every earlier lock of its mutex to be
 * released, so a recursive mutex's owner could not lock it again. */
#include <pthread.h>
pthread_mutex_t m;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
