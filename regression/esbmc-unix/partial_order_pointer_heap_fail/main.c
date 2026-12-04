/* #10990: main may read the heap object before the thread writes it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
void *t(void *arg)
{
  *p = 2;
  return 0;
}
int main(void)
{
  pthread_t id;
  p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 1;
  pthread_create(&id, 0, t, 0);
  assert(*p == 2);
  pthread_join(id, 0);
  return 0;
}
