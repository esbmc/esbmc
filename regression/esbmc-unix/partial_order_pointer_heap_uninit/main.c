/* #10990: the thread reads p after main has initialised its target. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
void *t(void *arg)
{
  int *q = p;
  if (q)
    assert(*q == 1);
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int *q = malloc(sizeof(int));
  if (!q)
    return 0;
  *q = 1;
  p = q;
  pthread_join(id, 0);
  return 0;
}
