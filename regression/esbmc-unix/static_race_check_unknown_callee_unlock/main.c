#include <pthread.h>
int x;
pthread_mutex_t m;
void release(void) { pthread_mutex_unlock(&m); }
void *t(void *a)
{
  pthread_mutex_lock(&m);
  release();
  x++;
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&m);
  x = 2;
  pthread_mutex_unlock(&m);
  return 0;
}
