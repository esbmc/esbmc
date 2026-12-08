/* #10990: main may free the heap object before the thread writes it. */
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
  pthread_create(&id, 0, t, p);
  free(p);
  pthread_join(id, 0);
  return 0;
}
