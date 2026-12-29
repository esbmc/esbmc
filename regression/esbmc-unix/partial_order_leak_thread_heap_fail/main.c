#include <pthread.h>
#include <stdlib.h>
int *g;
int nondet_int(void);
void *alloc(void *arg)
{
  g = malloc(sizeof(int));
  return 0;
}
void *release(void *arg)
{
  if (nondet_int())
    free(g);
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, alloc, 0);
  pthread_join(a, 0);
  pthread_create(&b, 0, release, 0);
  pthread_join(b, 0);
  return 0;
}
