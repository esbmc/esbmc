#include <stdlib.h>
#include <assert.h>

int main()
{
  assert(abs(-0.5) == 0.5);
  assert(abs(-5000000000LL) == 5000000000LL);
}
