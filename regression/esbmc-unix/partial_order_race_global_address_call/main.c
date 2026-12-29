/* #10990: each thread increments its own element of a global array through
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
  inc(&a[0]);
  pthread_join(id, 0);
  return 0;
}
