#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
pthread_mutex_t other = PTHREAD_MUTEX_INITIALIZER;
void *worker(void *arg)
{
  pthread_mutex_t *p = arg;
  if (x)
    p = &other;
  pthread_mutex_lock(p);
  x++;
  pthread_mutex_unlock(p);
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, &m);
  pthread_mutex_lock(&m);
  x++;
  pthread_mutex_unlock(&m);
  pthread_join(t, 0);
  return 0;
}
