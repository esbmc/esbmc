/* #10990: the thread may read the heap object before main writes it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  assert(*(int *)arg == 1);
  return 0;
}
int main(void)
{
  pthread_t id;
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 0;
  pthread_create(&id, 0, t, p);
  *p = 1;
  pthread_join(id, 0);
  return 0;
}
