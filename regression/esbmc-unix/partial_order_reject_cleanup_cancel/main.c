/* #10990: symex ends a cancelled thread without its cleanup handlers. */
#include <pthread.h>

int x;

void set(void *arg)
{
  x = 1;
}

void *worker(void *arg)
{
  pthread_cleanup_push(set, 0);
  pthread_testcancel();
  pthread_cleanup_pop(0);
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  pthread_cancel(t);
  pthread_join(t, 0);
  return 0;
}
