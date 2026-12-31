#include <assert.h>
#include <pthread.h>
int x, y;
void *work(void *arg)
{
  if (y == 1)
    x = y;
  int b = x;
  assert(b != 3);
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, 0);

  y = 1;
  y = 2;
}
