/* #10990: a read whose index is read through a pointer. */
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
  int v = a[*p];
  return v;
}
