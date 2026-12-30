#define _XOPEN_SOURCE 600
#include <assert.h>
#include <stdlib.h>

int main()
{
  unsigned short state[3] = {1, 2, 3};
  srand48(7);
  double value = drand48();
  assert(value >= 0.0 && value < 1.0);
  value = erand48(state);
  assert(value >= 0.0 && value < 1.0);
  assert(lrand48() >= 0 && nrand48(state) <= 2147483647);
  long number = mrand48();
  assert(number >= -2147483647 - 1 && number <= 2147483647);
  unsigned short *previous = seed48(state);
  assert(previous[2] <= 65535);
}
