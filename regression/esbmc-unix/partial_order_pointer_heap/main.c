/* #10990: main points a global pointer at a heap object a thread writes. */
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
  pthread_join(id, 0);
  assert(*p == 2);
  return 0;
}
