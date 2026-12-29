// https://github.com/esbmc/esbmc/issues/12676
#include <assert.h>

unsigned int count;

void rec(unsigned int low)
{
  if (low >= 2)
  {
    rec(low - 1);
    count = count + 1;
    rec(low - 2);
  }
  else
  {
    int base = 1;
    (void)base;
  }
}

int main(void)
{
  rec(3);
  assert(count == 1);
  return 0;
}
