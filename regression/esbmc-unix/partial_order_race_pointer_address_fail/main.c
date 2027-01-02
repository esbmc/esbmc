#include <pthread.h>
int x, y;
int *p;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *t(void *arg)
{
  int **q = &p;
  *q = &y;
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  int **q = &p;
  *q = &x;
  pthread_join(a, 0);
  return 0;
}
