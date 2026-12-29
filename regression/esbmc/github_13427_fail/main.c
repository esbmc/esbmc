// #13427: the sum is written through the last argument, so it is 3 here.
#include <assert.h>
#include <immintrin.h>

int main(void)
{
  unsigned int sum = 0;
  _addcarry_u32(0, 1, 2, &sum);
  assert(sum != 3);
  return 0;
}
