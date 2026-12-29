#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
int *p;
int *make(void)
{
  int *a = malloc(sizeof(int));
  if (a)
    *a = 1;
  return a;
}
void *t(void *arg)
{
  *p = 2;
  return 0;
}
int main(void)
{
  pthread_t id;
  p = make();
  if (!p)
    return 0;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(*p == 2);
  return 0;
}
