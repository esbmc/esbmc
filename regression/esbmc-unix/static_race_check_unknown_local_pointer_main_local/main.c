#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  int *p = arg;
  *p = 1;
  return 0;
}
/* The worker writes main's own variable. */
int main(void)
{
  pthread_t t;
  int y = 0;
  pthread_create(&t, 0, worker, &y);
  y = 2;
  return 0;
}
