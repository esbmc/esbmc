#include <threads.h>
mtx_t m;
cnd_t c;
int ready;
int t(void *a)
{
  mtx_lock(&m);
  ready = 1;
  cnd_signal(&c);
  mtx_unlock(&m);
  return 0;
}
int main()
{
  thrd_t a;
  mtx_init(&m, mtx_plain);
  cnd_init(&c);
  thrd_create(&a, t, 0);
  mtx_lock(&m);
  while (!ready)
    cnd_wait(&c, &m);
  mtx_unlock(&m);
  thrd_join(a, 0);
  return 0;
}
