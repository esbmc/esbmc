/* #10990: thrd_join reads the int a thread returns or passes to thrd_exit. */
#include <threads.h>
#include <assert.h>
int x;
int t(void *a)
{
  x = 1;
  return 7;
}
int u(void *a)
{
  thrd_exit(-5);
}
int main()
{
  thrd_t a, b;
  int r = 0, s = 0;
  thrd_create(&a, t, 0);
  thrd_create(&b, u, 0);
  assert(thrd_join(a, &r) == thrd_success);
  assert(thrd_join(b, &s) == thrd_success);
  assert(r == 7 && s == -5 && x == 1);
  return 0;
}
