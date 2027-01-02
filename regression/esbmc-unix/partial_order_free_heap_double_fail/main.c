/* #10990: the thread and main both free the heap object. */
#include <pthread.h>
#include <stdlib.h>
void *t(void *arg)
{
  free(arg);
  return 0;
}
int main(void)
{
  pthread_t id;
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  pthread_create(&id, 0, t, p);
  pthread_join(id, 0);
  free(p);
  return 0;
}
