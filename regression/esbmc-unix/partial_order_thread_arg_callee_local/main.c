/* #10990: a thread writes a local of the function that spawns it. */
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
  pthread_join(id, 0);
  assert(v == 2);
}
int main()
{
  run();
  return 0;
}
