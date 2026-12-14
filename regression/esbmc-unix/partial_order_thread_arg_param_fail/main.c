/* #10990: the spawner may read its parameter before the thread writes it. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
void run(int v)
{
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  assert(v == 2);
  pthread_join(id, 0);
}
int main()
{
  run(1);
  return 0;
}
