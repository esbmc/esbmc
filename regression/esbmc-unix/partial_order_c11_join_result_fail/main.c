/* #10990: u ends with -5, not 5. */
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
  thrd_join(a, &r);
  thrd_join(b, &s);
  assert(r == 7 && s == 5 && x == 1);
  return 0;
}
