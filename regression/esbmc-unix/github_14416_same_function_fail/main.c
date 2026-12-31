#include <assert.h>
#include <pthread.h>
int x, y;
void *work(void *arg)
{
  int b = x;
  if (arg)
  {
    if (b == 2)
      y = 1;
  }
  else
  {
    int c = y;
    assert(!(b == 1 && c == 1));
  }
  return 0;
}
int main(void)
{
  pthread_t h1, h2;
  pthread_create(&h1, 0, work, (void *)1);
  pthread_create(&h2, 0, work, (void *)0);
  x = 1;
  x = 2;
  pthread_join(h1, 0);
  pthread_join(h2, 0);
}
