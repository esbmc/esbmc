/* #10990: a read event names one element of the array it reads. */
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
  pthread_create(&id, 0, t, 0);
  int l = a[0] + a[1];
  return 0;
}
