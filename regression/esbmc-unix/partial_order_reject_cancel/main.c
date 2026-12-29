/* #10990: a cancellation request on a thread id read from a global. */
#include <pthread.h>

pthread_t id;

void *t(void *arg)
{
  pthread_testcancel();
  return 0;
}

int main()
{
  pthread_create(&id, 0, t, 0);
  pthread_cancel(id);
  pthread_join(id, 0);
  return 0;
}
