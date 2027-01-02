/* #10990: whenever the thread sees the heap object, main has stored 5 in it. */
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int g;
int *p = &g;
void *t(void *arg)
{
  int *r = p;
  int x = *r;
  assert(r == &g || x == 5);
  return 0;
}
int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int *q = malloc(sizeof(int));
  *q = 5;
  p = q;
  pthread_join(id, 0);
  return 0;
}
