/* #10990: thrd_current returns the id thrd_create gave the thread. */
#include <threads.h>
#include <assert.h>
thrd_t main_id, seen;
int t(void *arg)
{
  seen = thrd_current();
  return 0;
}
int main()
{
  thrd_t id;
  main_id = thrd_current();
  thrd_create(&id, t, 0);
  thrd_join(id, 0);
  assert(thrd_equal(seen, id));
  assert(!thrd_equal(seen, main_id));
  return 0;
}
