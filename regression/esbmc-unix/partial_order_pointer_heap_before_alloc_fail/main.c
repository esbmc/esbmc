/* #10990: the thread may dereference p before main allocates, while p still
 * points to g, and so see flag unset. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int g;
int *p = &g;
int flag;
void *t(void *arg)
{
  int x = *p;
  assert(flag == 1);
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  flag = 1;
  p = malloc(sizeof(int));
  pthread_join(id, 0);
  return 0;
}
