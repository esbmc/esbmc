/* #10990: a joined thread has ended, so thrd_detach fails. */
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
  thrd_join(id, 0);
  int r = thrd_detach(id);
  assert(r == thrd_error);
  return 0;
}
