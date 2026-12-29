/* #10990: an index read through a pointer names the element it selects. */
#include <pthread.h>
int a[2];
void *t(void *arg)
{
  a[1] = 1;
  return 0;
}
int main()
{
  pthread_t id;
  int k = 0;
  int *p = &k;
  pthread_create(&id, 0, t, 0);
  a[*p] = 1;
  return 0;
}
