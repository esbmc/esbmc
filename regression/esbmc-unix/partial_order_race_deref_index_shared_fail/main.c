/* #10990: an index read through a pointer to a global that another thread
 * writes names the element of the value this read sees. */
#include <pthread.h>
_Atomic int i;
int a[3];
void *t(void *arg)
{
  i = 1;
  a[1] = 1;
  return 0;
}
int main()
{
  pthread_t id;
  _Atomic int *p = &i;
  pthread_create(&id, 0, t, 0);
  int v = a[*p];
  return v;
}
