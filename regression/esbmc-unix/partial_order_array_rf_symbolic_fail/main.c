/* #10990: t2 may write a[1] through a symbolic index before main reads it. */
#include <pthread.h>
#include <assert.h>
int a[4];
unsigned nondet_uint();
void *t1(void *arg)
{
  a[0] = 1;
  return 0;
}
void *t2(void *arg)
{
  unsigned i = nondet_uint() % 2;
  a[i] = 2;
  return 0;
}
int main()
{
  pthread_t x, y;
  pthread_create(&x, 0, t1, 0);
  pthread_create(&y, 0, t2, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);
  assert(a[1] != 2);
  return 0;
}
