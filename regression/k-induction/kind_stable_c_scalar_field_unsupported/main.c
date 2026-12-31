#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

struct counter
{
#ifdef FLOAT_FIELD
  float value;
#else
  unsigned value;
#endif
};

struct wrapper
{
  struct counter *counter;
};

unsigned nondet_uint(void);

#ifdef FUNCTION_CALL
static unsigned sample(void)
{
  return nondet_uint();
}
#endif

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
#ifdef FLOAT_FIELD
    assert(counter->value >= 0);
#else
    assert(counter->value == i);
#endif
#ifdef PRINTF
    printf("iteration: %u\n", i);
#endif
    ++counter->value;
#ifdef FUNCTION_CALL
    if (sample() == 123)
      continue;
#endif
  }
}
