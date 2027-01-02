/* #10990: cnd_timedwait returns with the mutex held, whether it times out or
 * not, so t cannot write x between main's write and its assertion. */
#include <threads.h>
#include <assert.h>
#include <time.h>
int x;
mtx_t m;
cnd_t c;
struct timespec ts;
int t(void *a)
{
  mtx_lock(&m);
  x = 2;
  cnd_signal(&c);
  mtx_unlock(&m);
  return 0;
}
int main()
{
  thrd_t id;
  mtx_init(&m, mtx_timed);
  cnd_init(&c);
  thrd_create(&id, t, 0);
  mtx_lock(&m);
  cnd_timedwait(&c, &m, &ts);
  x = 1;
  assert(x == 1);
  mtx_unlock(&m);
  thrd_join(id, 0);
  return 0;
}
