/* #10990: the thread may have ended, so thrd_detach may fail. */
#include <assert.h>
#include <threads.h>
int t(void *a)
{
  return 0;
}
int main(void)
{
  thrd_t id;
  thrd_create(&id, t, 0);
  int r = thrd_detach(id);
  assert(r == thrd_success);
  return 0;
}
