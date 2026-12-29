#include <pthread.h>
int x, y;
int *p;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  int **q = &p;
  pthread_mutex_lock(&m);
  *q = &y;
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  int **q = &p;
  pthread_mutex_lock(&m);
  *q = &x;
  pthread_mutex_unlock(&m);
  pthread_join(a, 0);
  return 0;
}
