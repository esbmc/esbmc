/* #10990: u updates x without the mutex, so an update may be lost. */
#include <threads.h>
#include <assert.h>
mtx_t m;
int x;
int t(void *a)
{
  mtx_lock(&m);
  int tmp = x;
  x = tmp + 1;
  mtx_unlock(&m);
  return 0;
}
int u(void *a)
{
  int tmp = x;
  x = tmp + 1;
  return 0;
}
int main()
{
  thrd_t a, b;
  mtx_init(&m, mtx_plain);
  thrd_create(&a, t, 0);
  thrd_create(&b, u, 0);
  thrd_join(a, 0);
  thrd_join(b, 0);
  assert(x == 2);
  return 0;
}
