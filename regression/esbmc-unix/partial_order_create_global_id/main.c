#include <pthread.h>
#include <assert.h>
int x, y;
pthread_t a, b;
void *ta(void *arg)
{
  x = 1;
  return 0;
}
void *tb(void *arg)
{
  y = 1;
  return 0;
}
int main(void)
{
  pthread_create(&a, 0, ta, 0);
  pthread_create(&b, 0, tb, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 1 && y == 1);
  return 0;
}
