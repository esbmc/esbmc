/* #10990: the race check names events by global. */
/* #10990: main reads its local before the thread's write may happen. */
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
  assert(v == 1);
  pthread_join(id, 0);
  return 0;
}
