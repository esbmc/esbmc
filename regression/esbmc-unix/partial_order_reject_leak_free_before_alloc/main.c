/* Symex runs main, and its free, before t allocates g. */
#include <pthread.h>
#include <stdlib.h>
int *g;
void *t(void *arg)
{
  g = malloc(sizeof(int));
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  free(g);
  return 0;
}
