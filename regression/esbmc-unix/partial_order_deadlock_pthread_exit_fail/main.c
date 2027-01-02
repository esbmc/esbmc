/* #10990: main exits with pthread_exit while it holds the lock its thread
   waits for, so the thread outlives main and deadlocks. */
#include <pthread.h>
pthread_mutex_t m;

void *w(void *p)
{
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  return 0;
}

int main(void)
{
  pthread_t a;
  pthread_mutex_init(&m, 0);
  pthread_mutex_lock(&m);
  pthread_create(&a, 0, w, 0);
  pthread_exit(0);
}
