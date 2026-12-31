#include <assert.h>
#include <string.h>

float nondet_float();

int main()
{
  float x = nondet_float();
  unsigned bits;
  memcpy(&bits, &x, sizeof bits);
  // Only a NaN's sign and payload are open.
  if (x != x)
    assert((bits & 0x7fffffff) > 0x7f800000);
  else
  {
    float back;
    memcpy(&back, &bits, sizeof back);
    assert(back == x);
    assert((bits >> 31) == (__builtin_signbitf(x) != 0));
  }
}
