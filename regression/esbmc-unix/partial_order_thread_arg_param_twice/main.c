/* #10990: each call of the spawner gives its parameter a new lifetime. */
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
  int old = v;
  pthread_create(&id, 0, t, &v);
  pthread_join(id, 0);
  assert(v == old + 1);
}
int main()
{
  run(1);
  run(2);
  return 0;
}
