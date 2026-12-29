#include <pthread.h>

int x;

void set(void *arg)
{
  x = 1;
}

void *worker(void *arg)
{
  pthread_cleanup_push(set, 0);
  pthread_exit(0);
  pthread_cleanup_pop(0);
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  return 0;
}
