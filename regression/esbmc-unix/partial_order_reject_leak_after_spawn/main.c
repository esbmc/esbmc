/* Symex runs main before t, so the valid bits at abort() lack t's frees. */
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
  abort();
}
