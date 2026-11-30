/* #10990: mtx_lock and mtx_unlock are the LOCK and UNLOCK events of the
 * pthread mutex the C11 model wraps, so no update is lost. */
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
int main()
{
  thrd_t a, b;
  mtx_init(&m, mtx_plain);
  thrd_create(&a, t, 0);
  thrd_create(&b, t, 0);
  thrd_join(a, 0);
  thrd_join(b, 0);
  assert(x == 2);
  mtx_destroy(&m);
  return 0;
}
