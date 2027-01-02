/* With --deadlock-check, the cut of main's recursion does not hide t's
   assertion, which a run reaches before main gets to the cut. */
#include <pthread.h>
#include <assert.h>
int x;
int rec(int n)
{
  if (n == 0)
    return 0;
  x = x + 1;
  return rec(n - 1) + 1;
}
void *t(void *a)
{
  assert(0);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  rec(5);
  return 0;
}
