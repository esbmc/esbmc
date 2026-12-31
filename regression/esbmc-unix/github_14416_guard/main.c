#include <assert.h>
#include <pthread.h>
_Bool nondet_bool(void);
_Bool y, p;
void *work(void *arg)
{
  if (y)
    return 0;
  _Bool b = y;
  assert(!b || !p);
  return 0;
}
int main(void)
{
  p = nondet_bool();
  y = 1;
  pthread_t t;
  pthread_create(&t, 0, work, 0);
  y = p;
  y = 1;
}
