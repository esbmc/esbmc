/* #10990: a thread writes main's __thread object through a global pointer, and
 * main writes it by name without the mutex. */
#include <pthread.h>
__thread int data;
int *p;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  *p = 2;
  pthread_mutex_unlock(&m);
  data = 3;
  return 0;
}
int main()
{
  pthread_t a;
  p = &data;
  pthread_create(&a, 0, t, 0);
  data = 1;
  pthread_join(a, 0);
  return 0;
}
