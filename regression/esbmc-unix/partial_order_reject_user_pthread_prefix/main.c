#include <pthread.h>

pthread_mutex_t m;
int x;

void pthread_mutex_lock_logged(pthread_mutex_t *mutex)
{
  pthread_mutex_lock(mutex);
}

void *t(void *arg)
{
  pthread_mutex_lock_logged(&m);
  x = 1;
  pthread_mutex_unlock(&m);
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
