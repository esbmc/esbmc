/* #10990: the thread writes main's local without the mutex. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  *(int *)arg = 2;
  return 0;
}
int main()
{
  int v = 1;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  pthread_mutex_lock(&m);
  v = 3;
  pthread_mutex_unlock(&m);
  pthread_join(id, 0);
  return 0;
}
