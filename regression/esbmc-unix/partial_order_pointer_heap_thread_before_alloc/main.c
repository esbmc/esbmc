/* #10990: after the join, main dereferences the thread's object. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int g;
int *p = &g;
int flag;
void *t(void *arg)
{
  flag = 1;
  p = malloc(2 * sizeof(int));
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  int x = *p;
  assert(flag == 1);
  return 0;
}
