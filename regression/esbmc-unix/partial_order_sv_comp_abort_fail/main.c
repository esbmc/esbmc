/* An execution in which t2 does not abort still reaches the claim. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
_Atomic int x;
int y;
int nondet_int(void);
void *t1(void *arg)
{
  x++;
  return 0;
}
void *t2(void *arg)
{
  if (x < 0)
    abort();
  x--;
  return 0;
}
int main()
{
  x = nondet_int();
  y = x;
  if (x == 2147483647)
    return 0;
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x != y);
  return 0;
}
