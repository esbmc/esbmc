/* #10990: a parameter has no declaration to record its lifetime. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
void spawn(int v)
{
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  pthread_join(id, 0);
  assert(v == 1);
}
int main()
{
  spawn(0);
  return 0;
}
