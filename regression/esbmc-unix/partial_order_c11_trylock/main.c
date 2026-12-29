/* #10990: mtx_trylock returns thrd_success only if it holds the mutex. */
#include <threads.h>
#include <assert.h>
mtx_t m;
int x, done1, done2;
int t(void *a)
{
  int r = mtx_trylock(&m);
  assert(r == thrd_success || r == thrd_busy);
  if (r == thrd_success)
  {
    int tmp = x;
    x = tmp + 1;
    done1 = 1;
    mtx_unlock(&m);
  }
  return 0;
}
int u(void *a)
{
  mtx_lock(&m);
  int tmp = x;
  x = tmp + 1;
  done2 = 1;
  mtx_unlock(&m);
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
  assert(x == done1 + done2);
  return 0;
}
