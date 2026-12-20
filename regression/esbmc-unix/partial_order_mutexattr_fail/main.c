/* #10990: a mutex initialised from a normal mutex attribute is a mutex. */
#include <pthread.h>
#include <assert.h>
int x;
pthread_mutex_t m;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t id1, id2;
  pthread_mutexattr_t attr;
  int kind;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_NORMAL);
  pthread_mutexattr_gettype(&attr, &kind);
  assert(kind == PTHREAD_MUTEX_NORMAL);
  pthread_mutex_init(&m, &attr);
  pthread_mutexattr_destroy(&attr);
  pthread_create(&id1, 0, t, 0);
  pthread_create(&id2, 0, t, 0);
  pthread_join(id1, 0);
  pthread_join(id2, 0);
  assert(x != 2);
  return 0;
}
