/* With --deadlock-check, the writes to x race in a run where one thread
   never finishes. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *t(void *a)
{
  x = 1;
  pthread_mutex_lock(&m);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  x = 2;
  pthread_mutex_lock(&m);
  return 0;
}
