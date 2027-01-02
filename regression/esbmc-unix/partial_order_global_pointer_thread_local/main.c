/* #10990: a thread stores its local's address in a global pointer, and main
 * reads the pointer but not the local after the thread ends. */
#include <pthread.h>
#include <assert.h>
int *p;
void *t(void *arg)
{
  int l = 1;
  int *q = &l;
  p = q;
  assert(*p == 1);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  assert(p != 0);
  return 0;
}
