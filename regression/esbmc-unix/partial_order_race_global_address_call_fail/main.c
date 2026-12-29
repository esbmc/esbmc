/* #10990: two threads increment the same element of a global array through
   a pointer passed to a function. */
#include <pthread.h>
int a[4];
void inc(int *c)
{
  *c = *c + 1;
}
void *t(void *arg)
{
  inc(&a[1]);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  inc(&a[1]);
  pthread_join(id, 0);
  return 0;
}
