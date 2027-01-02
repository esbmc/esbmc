#include <pthread.h>
#include <cassert>
#include <cstdlib>
int *make()
{
  int *a = (int *)malloc(sizeof(int));
  if (a)
    *a = 1;
  return a;
}
int *p = make();
void *t(void *)
{
  if (p)
    *p = 2;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(!p || *p == 2);
  return 0;
}
