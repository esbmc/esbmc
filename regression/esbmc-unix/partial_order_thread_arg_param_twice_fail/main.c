/* #10990: the second call's parameter starts at 2, not at the first's end. */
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
  run(2);
  return 0;
}
