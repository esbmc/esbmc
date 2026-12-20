// #11422: under --partial-order, a call's result stored through a pointer
// that may name several shared globals, through a shared pointer another
// thread changed, or through a char pointer into an int, is a write to them.
#include <assert.h>
#include <pthread.h>

int a, b, c, d, e;
int *gp = &c;
int nondet_int(void);

int one(void)
{
  return 1;
}

char one_char(void)
{
  return 1;
}

void *t(void *arg)
{
  int *p = nondet_int() ? &a : &b;
  *p = one();
  gp = &d;
  char *q = (char *)&e;
  *q = one_char();
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  *gp = one();
  assert(a + b == 1);
  assert(c == 0 && d == 1);
  assert(e != 0);
  return 0;
}
