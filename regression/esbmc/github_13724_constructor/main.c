// #13724: constructor functions run before main, by priority, then in
// declaration order.
#include <assert.h>

int trace;

__attribute__((constructor)) void third(void)
{
  trace = trace * 10 + 3;
}

__attribute__((constructor(200))) void second(void)
{
  trace = trace * 10 + 2;
}

__attribute__((constructor)) void fourth(void)
{
  trace = trace * 10 + 4;
}

__attribute__((constructor(101))) void first(void)
{
  trace = trace * 10 + 1;
}

int main(void)
{
  assert(trace == 1234);
  return 0;
}
