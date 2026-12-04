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
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  free(p);
  return 0;
}
