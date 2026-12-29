/* #10990: main reads a[1] and then a[0]; if it sees t1's second write, it
 * also sees the first. */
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
  assert(r1 == 0 || r0 == 1);
  return 0;
}
