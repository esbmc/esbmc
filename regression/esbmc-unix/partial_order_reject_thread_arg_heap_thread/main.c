#include <pthread.h>
#include <stdlib.h>
void *u(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
void *t(void *arg)
{
  pthread_t id;
  int *q = malloc(sizeof(int));
  pthread_create(&id, 0, u, q);
  pthread_join(id, 0);
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
