#include <threads.h>
mtx_t m;
int t(void *a)
{
  mtx_lock(&m);
  return 0;
}
int main()
{
  thrd_t a;
  mtx_init(&m, mtx_plain);
  thrd_create(&a, t, 0);
  thrd_join(a, 0);
  mtx_lock(&m);
  return 0;
}
