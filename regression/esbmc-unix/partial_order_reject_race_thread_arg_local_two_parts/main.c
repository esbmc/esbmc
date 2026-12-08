/* #10990: a read event names one element of the array it reads. */
#include <pthread.h>
void *t(void *arg)
{
  int l = ((int *)arg)[0] + ((int *)arg)[1];
  return 0;
}
int main()
{
  int a[2] = {0, 0};
  pthread_t id;
  pthread_create(&id, 0, t, a);
  pthread_join(id, 0);
  return 0;
}
