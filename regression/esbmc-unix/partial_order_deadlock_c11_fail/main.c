/* #10990: main and t take a and b in opposite orders, so each may wait for
 * the other. */
#include <threads.h>
mtx_t a, b;
int t(void *arg)
{
  mtx_lock(&b);
  mtx_lock(&a);
  mtx_unlock(&a);
  mtx_unlock(&b);
  return 0;
}
int main()
{
  thrd_t id;
  mtx_init(&a, mtx_plain);
  mtx_init(&b, mtx_plain);
  thrd_create(&id, t, 0);
  mtx_lock(&a);
  mtx_lock(&b);
  mtx_unlock(&b);
  mtx_unlock(&a);
  thrd_join(id, 0);
  return 0;
}
