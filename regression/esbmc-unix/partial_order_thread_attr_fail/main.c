/* #10990: a thread's attributes do not change what it does. */
#include <pthread.h>
#include <assert.h>
int x;
pthread_mutex_t m;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  x = x + 1;
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t id1, id2;
  pthread_attr_t attr;
  pthread_mutex_init(&m, 0);
  if (pthread_attr_init(&attr))
    return 0;
  if (pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_JOINABLE))
    return 0;
  pthread_create(&id1, &attr, t, 0);
  pthread_create(&id2, &attr, t, 0);
  pthread_join(id1, 0);
  pthread_join(id2, 0);
  pthread_attr_destroy(&attr);
  assert(x == 1);
  return 0;
}
