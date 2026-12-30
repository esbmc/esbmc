#define _XOPEN_SOURCE 600
#include <assert.h>
#include <stdlib.h>

int main()
{
  unsigned short state[3] = {1, 2, 3};
  erand48(state);
  assert(state[0] == 1);
}
