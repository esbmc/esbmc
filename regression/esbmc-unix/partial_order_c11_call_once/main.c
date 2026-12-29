/* #10990: call_once runs its function once, whichever thread gets there
 * first. */
#include <threads.h>
#include <assert.h>
once_flag f = ONCE_FLAG_INIT;
int calls;
void init(void)
{
  calls = calls + 1;
}
int t(void *a)
{
  call_once(&f, init);
  assert(calls == 1);
  return 0;
}
int main()
{
  thrd_t a, b;
  thrd_create(&a, t, 0);
  thrd_create(&b, t, 0);
  thrd_join(a, 0);
  thrd_join(b, 0);
  assert(calls == 1);
  return 0;
}
