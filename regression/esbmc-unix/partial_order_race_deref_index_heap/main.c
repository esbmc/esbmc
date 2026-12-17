/* #10990: an index read through a pointer to a heap object. */
#include <pthread.h>
#include <stdlib.h>
int a[3];
int *g;
void *t(void *arg)
{
  a[2] = 1;
  return 0;
}
int main()
{
  pthread_t id;
  g = malloc(sizeof(int));
  *g = 1;
  pthread_create(&id, 0, t, 0);
  int v = a[*g];
  return v;
}
