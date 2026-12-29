#include <assert.h>

struct halves
{
  unsigned lo, hi;
};

int main()
{
  int x;
  int *p = &x;
  struct halves h = *(struct halves *)&p;
  assert((((unsigned long)h.hi << 32) | h.lo) != (unsigned long)p);
}
