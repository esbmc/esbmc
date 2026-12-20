/* #10990: a thread assigns limit a call's result, so it stays an event, and
   main may read the thread's write before the join. */
#include <pthread.h>
#include <assert.h>
int limit = 1;
int zero(void)
{
  return 0;
}
void *t(void *a)
{
  limit = zero();
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  assert(limit == 1);
  pthread_join(id, 0);
  return 0;
}
