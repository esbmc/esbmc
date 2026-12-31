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
  a = 0;
  g = 0;
  pthread_create(&t, 0, work, 0);
  if (c)
    a = 0;
  else
    assert(g < 5);
  int l = g;
  assert(!(l == 1 && c));
}
