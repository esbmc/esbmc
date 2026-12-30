#include <assert.h>
#include <stdlib.h>

int main(void)
{
  unsigned seed = 1;
  rand_r(&seed);
  // the seed changes
  assert(seed == 1);
}
