#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int g, a;
void *work(void *arg)
{
  g = 1;
  g = 2;
  return 0;
}
void callee(void)
{
  if (nondet_int())
    a = 1;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, 0);
  if (nondet_int())
    callee();
  else
    assert(g != 1);
}
