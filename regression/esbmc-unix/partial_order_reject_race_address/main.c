/* #10990: an access through a pointer into an array has no footprint. */
#include <pthread.h>
int a[2];
void *t(void *arg)
{
  int *p = &a[1];
  *p = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  a[0] = 1;
  return 0;
}
