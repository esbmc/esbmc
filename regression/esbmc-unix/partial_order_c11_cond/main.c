/* #10990: cnd_wait takes its mutex back before it returns, so the other
 * thread's write cannot fall between the wait and the assertion. */
#include <threads.h>
#include <assert.h>
int x;
mtx_t m;
cnd_t c;
int t(void *a)
{
  mtx_lock(&m);
  x = 2;
  cnd_broadcast(&c);
  mtx_unlock(&m);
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
  cnd_destroy(&c);
  return 0;
}
