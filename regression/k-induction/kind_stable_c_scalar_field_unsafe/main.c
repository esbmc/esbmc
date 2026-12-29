#include <assert.h>
#include <stdlib.h>

struct counter
{
  unsigned value;
};

struct wrapper
{
  struct counter *counter;
};

unsigned nondet_uint(void);

int main(void)
{
  struct wrapper *wrapper = malloc(sizeof(*wrapper));
  if (!wrapper)
    return 0;
  wrapper->counter = malloc(sizeof(*wrapper->counter));
  if (!wrapper->counter)
    return 0;

  struct counter *counter = wrapper->counter;
  counter->value = 0;
  unsigned n = nondet_uint();
  for (unsigned i = 0; i < n; ++i)
  {
    assert(counter->value == i);
    counter->value += i == 3 ? 2 : 1;
  }
}
