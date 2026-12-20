/* #10990: the outer thread may read its local before the inner one
   writes it. */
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
  assert(v == 1);
  pthread_join(id, 0);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, outer, 0);
  pthread_join(id, 0);
  return 0;
}
