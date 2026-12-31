/* #10990: a thread writes main's __thread object through a global pointer, and
 * main writes it by name, both under a mutex. */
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
  pthread_mutex_lock(&m);
  data = 1;
  pthread_mutex_unlock(&m);
  pthread_join(a, 0);
  return 0;
}
