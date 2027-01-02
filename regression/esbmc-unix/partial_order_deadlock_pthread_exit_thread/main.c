/* #10990: a thread that ends with pthread_exit lets its joiner return. */
#include <pthread.h>
pthread_mutex_t m;

void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  pthread_exit(0);
}

int main()
{
  pthread_t id;
  pthread_mutex_init(&m, 0);
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  pthread_mutex_lock(&m);
  return 0;
}
