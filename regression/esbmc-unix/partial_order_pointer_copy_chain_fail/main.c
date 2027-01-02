/* #10990: p takes q's targets and q takes y's address through a local, each
 * in a thread spawned after the one that reads it, so symex runs three
 * times. */
#include <pthread.h>
#include <assert.h>
int x, y = 1, z = 2;
int *p = &x, *q = &x;
void *t1(void *arg)
{
  int *r = &y;
  q = r;
  return 0;
}
void *t2(void *arg)
{
  p = q;
  return 0;
}
void *t3(void *arg)
{
  int v = *p;
  assert(v == 0);
  return 0;
}
int main()
{
  pthread_t a, b, c;
  pthread_create(&c, 0, t3, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_create(&a, 0, t1, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  pthread_join(c, 0);
  return 0;
}
