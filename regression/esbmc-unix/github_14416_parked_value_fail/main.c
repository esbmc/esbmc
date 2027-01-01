#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int g;
void *work(void *arg)
{
  g = 2;
  return 0;
}
int main(void)
{
  pthread_t t;
  int c = nondet_int();
  pthread_create(&t, 0, work, 0);
  g = 1;
  if (c)
    g = 3;
  else
    assert(g != 2);
}
