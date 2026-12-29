#include <assert.h>
#include <stdlib.h>

int main(void)
{
  unsigned seed = 1;
  int r = rand_r(&seed);
  assert(r >= 0 && r <= RAND_MAX);
}
