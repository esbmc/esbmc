/* #10990: thrd_detach runs pthread_detach's model; a detached thread still
   runs. */
#include <assert.h>
#include <threads.h>
int x;
int t(void *a)
{
  x = 1;
  return 0;
}
int main(void)
{
  thrd_t id;
  thrd_create(&id, t, 0);
  thrd_detach(id);
  assert(x == 0 || x == 1);
  return 0;
}
