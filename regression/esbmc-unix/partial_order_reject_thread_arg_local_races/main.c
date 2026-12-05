/* #10990: a race claim on an array local to main would have no footprint. */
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
  pthread_join(id, 0);
  return 0;
}
