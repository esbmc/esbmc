#include <assert.h>

// a loop ends only if ESBMC can evaluate its bound
static int count(unsigned __int128 n)
{
  int i = 0;
  while (i < n)
    i++;
  return i;
}

int main(void)
{
  unsigned __int128 w = 12, one = 1, high = one << 100;
  assert(count(w >> 2) == 3);
  assert(count(high >> 98) == 4);
  assert(count((high | 6) & 7) == 6);
  assert(count((high ^ 5) - high) == 5);
  assert(count(~(~w)) == 12);
  assert(count(~w + 14) == 1);

  // rounds down and keeps the sign
  __int128 s = -((__int128)5 << 80);
  assert(count(-(s >> 81)) == 3);
  assert(count((unsigned __int128)s >> 126) == 3);
}
