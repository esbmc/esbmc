/* #10990: an mtx_recursive mutex is free once its owner unlocks it as many
 * times as it locked it, so the update after that may be lost. */
#include <threads.h>
#include <assert.h>
mtx_t m;
int x;
int t(void *a)
{
  mtx_lock(&m);
  mtx_lock(&m);
  int v = x;
  mtx_unlock(&m);
  mtx_unlock(&m);
  x = v + 1;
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
