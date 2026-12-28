#include <assert.h>
#include <math.h>

/* A direct call to fabs is lowered by the frontend; the pointer reaches the
 * library model. */
int main()
{
  double (*absolute)(double) = fabs;
  double x = -0.0;
  assert(!signbit(absolute(x)));
  assert(absolute(-2.5) == 2.5);
}
