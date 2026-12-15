/* #10990: two elements of a local read through a thread argument race only
   with writes to them. */
#include <pthread.h>
void *t(void *arg)
{
  int l = ((int *)arg)[0] + ((int *)arg)[1];
  return 0;
}
int main()
{
  int a[3] = {0, 0, 0};
  pthread_t id;
  pthread_create(&id, 0, t, a);
  a[2] = 1;
  pthread_join(id, 0);
  return 0;
}
