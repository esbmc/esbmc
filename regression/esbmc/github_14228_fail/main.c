// done() returns, and g() exits only after another call of f().
#include <stdlib.h>

void f(int n);

static void done(void)
{
}

static void g(int n)
{
  f(n - 1);
  exit(0);
}

void f(int n)
{
  if (n == 0)
    done();
  g(n);
  f(n - 1);
}

int main(void)
{
  f(20);
}
