#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int g, a;
void *work(void *arg)
{
  g = 1;
  return 0;
}
int main(void)
{
  pthread_t t;
  int c = nondet_int();
  pthread_create(&t, 0, work, 0);
  if (c)
    a = 1;
  else
    assert(g == 0 || g == 1);
}
