/* #10990: the second of two elements read in one statement races. */
#include <pthread.h>
int a[3];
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
  pthread_join(id, 0);
  return 0;
}
