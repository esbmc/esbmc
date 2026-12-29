/* #10990: a thread passes an object it allocates to a thread it spawns. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
void *u(void *arg)
{
  *(int *)arg = 2;
  return 0;
}
void *t(void *arg)
{
  pthread_t id;
  int *q = malloc(sizeof(int));
  if (!q)
    return 0;
  *q = 1;
  pthread_create(&id, 0, u, q);
  pthread_join(id, 0);
  assert(*q == 2);
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
