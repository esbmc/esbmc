#include <pthread.h>
#include <stdlib.h>
int nondet_int(void);
void *t(void *arg)
{
  *(int *)arg = 2;
  if (nondet_int())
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
  return 0;
}
