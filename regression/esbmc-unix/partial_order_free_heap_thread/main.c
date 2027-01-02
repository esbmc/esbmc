/* #10990: main frees an object a thread allocated, after joining it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
void *t(void *arg)
{
  int *q = malloc(sizeof(int));
  if (!q)
    return 0;
  *q = 1;
  p = q;
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  if (p)
  {
    assert(*p == 1);
    free(p);
  }
  return 0;
}
