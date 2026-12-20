/* #10990: t writes x without the mutex, so its write can fall between the
 * wait and the assertion. */
#include <threads.h>
#include <assert.h>
int x;
mtx_t m;
cnd_t c;
int t(void *a)
{
  x = 2;
  cnd_signal(&c);
  return 0;
}
int main()
{
  thrd_t id;
  mtx_init(&m, mtx_plain);
  cnd_init(&c);
  thrd_create(&id, t, 0);
  mtx_lock(&m);
  cnd_wait(&c, &m);
  x = 1;
  assert(x == 1);
  mtx_unlock(&m);
  thrd_join(id, 0);
  return 0;
}
