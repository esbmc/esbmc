/* #10990: main may read the object before the thread
 * initialises it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
void *t(void *arg)
{
  int *q = malloc(sizeof(int));
  if (!q)
    return 0;
  p = q;
  *q = 1;
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int *r = p;
  if (r)
    assert(*r == 1);
  pthread_join(id, 0);
  return 0;
}
