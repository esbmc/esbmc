/* #10990: a mutex keeps the writes of main's local apart. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  *(int *)arg = 2;
  pthread_mutex_unlock(&m);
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
