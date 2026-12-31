#include <assert.h>
#include <pthread.h>
int x, y;
void *t1(void *arg) { x = x + 1; return 0; }
void *t2(void *arg)
{
  int a = x;
  int b = x;
  assert(!(a == 1 && b == 2));
  return 0;
}
int main(void)
{
  pthread_t h1, h2;
  pthread_create(&h1, 0, t1, 0);
  pthread_create(&h2, 0, t2, 0);
  x = 0;
  pthread_join(h1, 0);
  pthread_join(h2, 0);
}
