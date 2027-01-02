/* --deadlock-check counts prefixes, in which t need not have freed p. */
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
  return 0;
}
