// The base case ends in a helper that calls exit().
#include <stdlib.h>

static void leave(int code)
{
  exit(code);
}

static void done(int n)
{
  if (n < 0)
    return;
  leave(0);
}

void f(int n)
{
  if (n == 0)
    done(n);
  f(n - 1);
}

int main(void)
{
  f(20);
}
