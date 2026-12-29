/* Each element write is an update: it keeps the other thread's element. */
#include <pthread.h>
#include <assert.h>
int a[2];
void *t0(void *p)
{
  a[0] = 1;
  return 0;
}
void *t1(void *p)
{
  a[1] = 2;
  return 0;
}
int main()
{
  pthread_t x, y;
  pthread_create(&x, 0, t0, 0);
  pthread_create(&y, 0, t1, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);
  assert(a[0] == 1 && a[1] == 2);
  return 0;
}
