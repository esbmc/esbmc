/* #10990: a spawned thread passes its own local to a thread it joins. */
#include <pthread.h>
#include <assert.h>
void *inner(void *arg)
{
  *(int *)arg += 1;
  return 0;
}
void *outer(void *arg)
{
  int v = 1;
  pthread_t id;
  pthread_create(&id, 0, inner, &v);
  pthread_join(id, 0);
  assert(v == 2);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, outer, 0);
  pthread_join(id, 0);
  return 0;
}
