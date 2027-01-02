/* #10990: main overwrites x before the spawn, so t's assumption fails and t
   never locks. */
#include <pthread.h>
pthread_mutex_t a = PTHREAD_MUTEX_INITIALIZER, b = PTHREAD_MUTEX_INITIALIZER;
int x;
extern void __VERIFIER_assume(int);
void *t(void *arg)
{
  __VERIFIER_assume(x == 0);
  pthread_mutex_lock(&b);
  pthread_mutex_lock(&a);
  pthread_mutex_unlock(&a);
  pthread_mutex_unlock(&b);
  return 0;
}
int main()
{
  pthread_t id;
  x = 1;
  pthread_create(&id, 0, t, 0);
  pthread_mutex_lock(&a);
  pthread_mutex_lock(&b);
  pthread_mutex_unlock(&b);
  pthread_mutex_unlock(&a);
  pthread_join(id, 0);
  return 0;
}
