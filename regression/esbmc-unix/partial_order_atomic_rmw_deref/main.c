/* #12412: an increment or compound assignment of an _Atomic element reached
 * through a pointer, or of an _Atomic field, is one atomic read-modify-write
 * (C11 6.5.2.4p2, 6.5.16.2p3), so neither thread's update is lost. */
#include <pthread.h>
#include <assert.h>
#include <stdlib.h>
_Atomic int *A;
int old;
struct
{
  _Atomic int n;
} s;
void *inc(void *arg)
{
  A[0]++;
  A[1] += 2;
  s.n++;
  return 0;
}
void *dec(void *arg)
{
  --A[0];
  old = A[1]--;
  s.n -= 3;
  return 0;
}
int main()
{
  A = malloc(2 * sizeof(_Atomic int));
  if (!A)
    return 0;
  A[0] = 0;
  A[1] = 0;
  pthread_t a, b;
  pthread_create(&a, 0, inc, 0);
  pthread_create(&b, 0, dec, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(A[0] == 0 && A[1] == 1 && s.n == -2);
  assert(old == 0 || old == 2);
  return 0;
}
