#include <math.h>

double fabs(double x)
{
  if (x == 0)
    return 0.0; // drops the sign of -0.0, C17 F.10.4.2
  return x < 0 ? -x : x;
}
