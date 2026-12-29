/* #11730: main halts at the loop bound after the second spawn, so its final
 * state lacks the second allocation, which the thread must still see. */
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
    int *t = alloc(sizeof(int));
    pthread_create(&id, NULL, thread, t);
  }
  return 0;
}
