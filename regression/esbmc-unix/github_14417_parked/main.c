#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int x;
void *t1(void *arg)
{
  if (nondet_int())
  {
    int r = x;
  }
  else
    x = 1;
  return 0;
}
int main(void)
{
  pthread_t h;
  pthread_create(&h, 0, t1, 0);
  int b = x;
  int a = x;
  assert(!(a == 0 && b == 1));
}
