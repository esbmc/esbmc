/* #10990: the thread reads the heap object before or after main writes it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  int v = *(int *)arg;
  assert(v == 0 || v == 1);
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
