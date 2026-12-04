/* #10990: two threads write different elements of a heap array. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
void *t1(void *arg)
{
  p[0] = 1;
  return 0;
}
void *t2(void *arg)
{
  p[1] = 2;
  return 0;
}
int main(void)
{
  pthread_t a, b;
  int *q = malloc(2 * sizeof(int));
  if (!q)
    return 0;
  q[0] = 0;
  q[1] = 0;
  p = q;
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(p[0] + p[1] == 3);
  return 0;
}
