/* #12412: the atomic increment is one step, and a third thread may still
 * read the value between the increment and the decrement. */
#include <pthread.h>
#include <assert.h>
#include <stdlib.h>
_Atomic int *A;
int seen;
void *inc(void *arg)
{
  A[0]++;
  return 0;
}
void *dec(void *arg)
{
  A[0]--;
  return 0;
}
void *observe(void *arg)
{
  seen = A[0];
  return 0;
}
int main()
{
  A = malloc(sizeof(_Atomic int));
  if (!A)
    return 0;
  A[0] = 0;
  pthread_t a, b, c;
  pthread_create(&a, 0, inc, 0);
  pthread_create(&b, 0, dec, 0);
  pthread_create(&c, 0, observe, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  pthread_join(c, 0);
  assert(seen != 1);
  return 0;
}
