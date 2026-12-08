/* #10990: main reads calls before either thread has to have run init. */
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
  return 0;
}
int main()
{
  thrd_t a, b;
  thrd_create(&a, t, 0);
  thrd_create(&b, t, 0);
  assert(calls == 1);
  thrd_join(a, 0);
  thrd_join(b, 0);
  return 0;
}
