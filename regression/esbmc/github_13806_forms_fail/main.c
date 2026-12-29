#include <assert.h>

extern int x;

int main(void)
{
  assert(x == 42);
  assert(x != 42);
}

int x = (int){42};
