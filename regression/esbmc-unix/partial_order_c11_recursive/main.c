/* #10990: an mtx_recursive mutex its owner holds nests. */
#include <threads.h>
#include <assert.h>
mtx_t m;
int x;
int t(void *a)
{
  mtx_lock(&m);
  mtx_lock(&m);
  x = x + 1;
  mtx_unlock(&m);
  mtx_unlock(&m);
  return 0;
}
int main()
{
  thrd_t a, b;
  mtx_init(&m, mtx_plain | mtx_recursive);
  thrd_create(&a, t, 0);
  thrd_create(&b, t, 0);
  thrd_join(a, 0);
  thrd_join(b, 0);
  assert(x == 2);
  return 0;
}
