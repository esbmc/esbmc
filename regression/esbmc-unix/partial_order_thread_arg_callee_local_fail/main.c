/* #10990: the spawner may read its local before the thread writes it. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
void run(void)
{
  int v = 1;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  assert(v == 2);
  pthread_join(id, 0);
}
int main()
{
  run();
  return 0;
}
