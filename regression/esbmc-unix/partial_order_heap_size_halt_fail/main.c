/* #11730: as partial_order_heap_size_halt, but the second object is too
 * small. */
#include <pthread.h>
#include <stdlib.h>
int nondet_int(void);
void *alloc(size_t size)
{
  void *p = malloc(size);
  if (p == 0)
    abort();
  return p;
}
void *thread(void *arg)
{
  int *t = arg;
  *t = 1;
  return NULL;
}
int main(void)
{
  pthread_t id;
  int n = nondet_int();
  for (int i = 0; i < n; i++)
  {
    int *t = alloc(i == 1 ? sizeof(char) : sizeof(int));
    pthread_create(&id, NULL, thread, t);
  }
  return 0;
}
