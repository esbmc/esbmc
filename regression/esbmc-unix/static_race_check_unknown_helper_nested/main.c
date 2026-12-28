#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  x++;
  return 0;
}
void start(pthread_t *t) { pthread_create(t, 0, worker, 0); }
void start_all(pthread_t *t) { start(t); }
/* start has one call site, in a function that runs twice. */
int main(void)
{
  pthread_t t1, t2;
  start_all(&t1);
  start_all(&t2);
  return 0;
}
