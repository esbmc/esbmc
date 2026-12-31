#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  x++;
  return 0;
}
void start(pthread_t *t) { pthread_create(t, 0, worker, 0); }
/* One call site in a loop also starts more than one worker. */
int main(void)
{
  pthread_t t[2];
  for (int i = 0; i < 2; i++)
    start(&t[i]);
  return 0;
}
