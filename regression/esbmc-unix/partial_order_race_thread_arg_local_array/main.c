/* #10990: the thread writes one element of main's array, main reads another. */
#include <pthread.h>
void *t(void *arg)
{
  ((int *)arg)[1] = 2;
  return 0;
}
int main()
{
  int a[2] = {0, 0};
  pthread_t id;
  pthread_create(&id, 0, t, a);
  int l = a[0];
  pthread_join(id, 0);
  return 0;
}
