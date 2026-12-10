/* #10990: the thread may read main's local before main assigns it. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  assert(*(int *)arg == 5);
  return 0;
}
int main()
{
  int v;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  v = 5;
  pthread_join(id, 0);
  return 0;
}
