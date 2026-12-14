/* #10990: two elements read in one statement race only with writes to them. */
#include <pthread.h>
int a[3];
void *t(void *arg)
{
  a[2] = 1;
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
