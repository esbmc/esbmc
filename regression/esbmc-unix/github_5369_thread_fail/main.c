/* Another thread may write an unresolvable location between two reads of it
 * (#5369). */
#include <assert.h>
#include <pthread.h>

unsigned long nondet_ulong(void);
int *p;

void *writer(void *arg)
{
  *p = 3;
  return arg;
}

int main(void)
{
  pthread_t t;
  p = (int *)nondet_ulong();
  pthread_create(&t, 0, writer, 0);
  int *q = p;
  int a = *q;
  int b = *q;
  assert(a == b);
  return 0;
}
