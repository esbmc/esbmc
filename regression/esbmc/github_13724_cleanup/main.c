// #13724: a cleanup function runs with the variable's address wherever its
// scope ends (break, return), newest variable first, after the return value
// is read.
#include <assert.h>

int trace;

void record(int *v)
{
  trace = trace * 10 + *v;
  *v = 0;
}

void record_any(void *v)
{
  record((int *)v);
}

int f(int n)
{
  __attribute__((cleanup(record_any))) int a = 1;
  for (int i = 0; i < 2; i++)
  {
    __attribute__((cleanup(record))) int b = 2;
    if (i == n)
      break;
  }
  __attribute__((cleanup(record))) int c = 3;
  return c;
}

int main(void)
{
  int r = f(0);
  assert(r == 3 && trace == 231);
  return 0;
}
