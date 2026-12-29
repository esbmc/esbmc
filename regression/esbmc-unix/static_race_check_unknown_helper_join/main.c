#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  x++;
  return 0;
}
void start(pthread_t *t) { pthread_create(t, 0, worker, 0); }
/* The join in main does not tell that worker has ended: start could have
 * stored any id. */
int main(void)
{
  pthread_t t;
  start(&t);
  pthread_join(t, 0);
  x = 1;
  return 0;
}
