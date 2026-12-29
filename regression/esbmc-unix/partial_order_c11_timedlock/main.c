/* #10990: a successful mtx_timedlock is a LOCK event, so no update is lost. */
#include <threads.h>
#include <assert.h>
#include <time.h>
mtx_t m;
int x;
struct timespec ts;
int t(void *a)
{
  if (mtx_timedlock(&m, &ts) != thrd_success)
    return 0;
  int tmp = x;
  x = tmp + 1;
  mtx_unlock(&m);
  return 1;
}
int main()
{
  thrd_t a, b;
  int ra, rb;
  mtx_init(&m, mtx_timed);
  thrd_create(&a, t, 0);
  thrd_create(&b, t, 0);
  thrd_join(a, &ra);
  thrd_join(b, &rb);
  assert(x == ra + rb);
  mtx_destroy(&m);
  return 0;
}
