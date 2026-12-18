/* #10990: main dereferences a global pointer to a local of a thread that has
 * ended. */
#include <pthread.h>
int *p;
void *t(void *arg)
{
  int l = 1;
  int *q = &l;
  p = q;
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  int v = *p;
  return 0;
}
