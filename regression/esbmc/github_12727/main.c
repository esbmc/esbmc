// https://github.com/esbmc/esbmc/issues/12727
#include <assert.h>

int main(void)
{
  unsigned long long a = 5000000000ull;
  unsigned long long b = a | 1;
  assert(b == 5000000001ull);
  return 0;
}
