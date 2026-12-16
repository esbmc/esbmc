#include <pthread.h>
#include <stdio.h>
#include <assert.h>
int a[2];
void *t(void *arg)
{
  sscanf("7", "%hhd", (signed char *)&a[1]);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  a[1] = 1;
  assert(a[1] == 1);
  return 0;
}
