#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  x++;
  return 0;
}
void start(pthread_t *t) { pthread_create(t, 0, worker, 0); }
/* Each call starts a worker, and the two race with each other. */
int main(void)
{
  pthread_t t1, t2;
  start(&t1);
  start(&t2);
  return 0;
}
