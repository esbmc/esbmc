/* #10990: the thread frees the heap object a global pointer reaches, and
   main reads it after the join. Symex runs main before the thread. */
#include <pthread.h>
#include <stdlib.h>
int *p;
void *t(void *arg)
{
  free(p);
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
  return *p;
}
