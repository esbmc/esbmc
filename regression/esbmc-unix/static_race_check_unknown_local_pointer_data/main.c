#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *worker(void *arg)
{
  int *p = arg;
  *p = 1;
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, &x);
  x = 2;
  return 0;
}
