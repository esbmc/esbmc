#include <assert.h>

/* A double constant narrowed to float drops fraction bits toward minus
 * infinity and wraps the integer part, as the solver's cast does. */
int main()
{
  double d = -0.00577027001418173;
  float f = (float)d;
  assert(f < -0.00577f);

  double big = 40000.25;
  float w = (float)big;
  assert(w > 0);
  return 0;
}
