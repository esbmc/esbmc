#include <pthread.h>

int g, h;
int *a[2] = {&g, &g};
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;

void *t(void *arg)
{
  a[0] = &h;
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_mutex_lock(&m);
  int *r = a[0];
  pthread_mutex_unlock(&m);
  *r = 1;
  pthread_join(id, 0);
  return 0;
}
