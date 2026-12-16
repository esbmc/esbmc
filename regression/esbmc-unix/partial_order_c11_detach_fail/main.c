/* #10990: detaching a thread twice is undefined, whichever thread runs first. */
#include <threads.h>
thrd_t id1, id2;
int t1(void *a)
{
  return 0;
}
int t2(void *a)
{
  thrd_detach(id1);
  return 0;
}
int main(void)
{
  thrd_create(&id1, t1, 0);
  thrd_create(&id2, t2, 0);
  thrd_detach(id1);
  return 0;
}
