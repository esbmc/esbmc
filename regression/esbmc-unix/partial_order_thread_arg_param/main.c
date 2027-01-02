/* #10990: a thread writes a parameter of the function that spawns it. */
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
  pthread_join(id, 0);
  assert(v == 2);
}
int main()
{
  run(1);
  return 0;
}
