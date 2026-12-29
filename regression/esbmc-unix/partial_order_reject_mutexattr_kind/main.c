/* #10990: symex reads the mutex kind only when the program sets a constant
 * one. */
#include <pthread.h>
pthread_mutex_t m;
int kind;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, kind);
  pthread_mutex_init(&m, &attr);
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
