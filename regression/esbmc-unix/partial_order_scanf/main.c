#include <pthread.h>
#include <stdio.h>
#include <assert.h>
int x;
void *t(void *arg)
{
  sscanf("7", "%d", &x);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  x = 1;
  assert(x == 1);
  return 0;
}
