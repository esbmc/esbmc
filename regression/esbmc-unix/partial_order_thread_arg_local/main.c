/* #10990: a thread writes a local of main through its argument. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
int main()
{
  int v = 1;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  pthread_join(id, 0);
  assert(v == 2);
  return 0;
}
