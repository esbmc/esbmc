#include <pthread.h>
#include <stdlib.h>
int *p;
void *t(void *arg)
{
  int *q = malloc(sizeof(int));
  p = q;
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
