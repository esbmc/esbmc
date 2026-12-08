/* #10990: main passes a heap object to a thread, which writes it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  *(int *)arg = 2;
  return 0;
}
int main(void)
{
  pthread_t id;
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  *p = 1;
  pthread_create(&id, 0, t, p);
  pthread_join(id, 0);
  assert(*p == 2);
  return 0;
}
