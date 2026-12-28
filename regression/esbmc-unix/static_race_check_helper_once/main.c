#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  x++;
  return 0;
}
void start(pthread_t *t) { pthread_create(t, 0, worker, 0); }
/* One worker, and main touches x only before it starts. */
int main(void)
{
  pthread_t t;
  x = 1;
  start(&t);
  pthread_join(t, 0);
  return 0;
}
