#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int g, a, h;
void *work(void *arg)
{
  g = 1;
  g = 2;
  return 0;
}
void *check(void *arg)
{
  g = 1;
  if (nondet_int())
    a = 1;
  else
    assert(g != 2 || h != 1);
  return 0;
}
int main(void)
{
  pthread_t t, u;
  pthread_create(&t, 0, check, 0);
  pthread_create(&u, 0, work, 0);
  if (nondet_int())
    a = 1;
  else
    h = 1;
}
