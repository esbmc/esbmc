#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  x++;
  return 0;
}
void start(pthread_t *t) { pthread_create(t, 0, worker, 0); }
pthread_t early;
/* Runs before main, whose write then races with the worker. */
__attribute__((constructor)) void before(void) { start(&early); }
int main(void)
{
  pthread_t t;
  x = 1;
  start(&t);
  return 0;
}
