/* #10990: main may read a[1] after t1's second write, and a[0] after it
 * too, though a later write to a[1] lies between t1's write to a[0] and
 * main's read of it. */
#include <pthread.h>
#include <assert.h>
int a[4];
void *t1(void *arg)
{
  a[0] = 1;
  a[1] = 1;
  return 0;
}
void *t2(void *arg)
{
  a[3] = 2;
  return 0;
}
int main()
{
  pthread_t x, y;
  pthread_create(&x, 0, t1, 0);
  pthread_create(&y, 0, t2, 0);
  int r1 = a[1];
  int r0 = a[0];
  assert(r1 == 0 || r0 == 0);
  return 0;
}
