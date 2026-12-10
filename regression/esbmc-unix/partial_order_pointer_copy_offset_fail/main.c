/* #10990: t1 points p at a[1] by pointer arithmetic, so the target symex
 * collects keeps its offset. */
#include <pthread.h>
#include <assert.h>
int x, a[2] = {2, 1};
int *p = &x;
void *t1(void *arg)
{
  int *q = a;
  p = q + 1;
  return 0;
}
void *t2(void *arg)
{
  int v = *p;
  assert(v == 0);
  return 0;
}
int main()
{
  pthread_t ta, tb;
  pthread_create(&tb, 0, t2, 0);
  pthread_create(&ta, 0, t1, 0);
  pthread_join(ta, 0);
  pthread_join(tb, 0);
  return 0;
}
