#include <threads.h>
#include <time.h>
mtx_t m;
struct timespec ts;
int t(void *a)
{
  mtx_lock(&m);
  return 0;
}
int main()
{
  thrd_t a;
  mtx_init(&m, mtx_timed);
  thrd_create(&a, t, 0);
  mtx_timedlock(&m, &ts);
  thrd_join(a, 0);
  return 0;
}
