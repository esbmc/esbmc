#include <pthread.h>

pthread_mutex_t m;

void *t(void *arg)
{
  pthread_mutex_init(&m, 0);
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  pthread_mutex_destroy(&m);
  return 0;
}
