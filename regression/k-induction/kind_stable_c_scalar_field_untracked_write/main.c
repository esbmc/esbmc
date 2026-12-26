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
  unsigned counter_pthread_lib = 0;
  for (unsigned i = 0; i < 20; ++i)
  {
    assert(counter_pthread_lib < 5);
    ++counter_pthread_lib;
    ++counter->value;
  }
}
