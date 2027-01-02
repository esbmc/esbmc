#define _GNU_SOURCE
#include <assert.h>
#include <math.h>

void sincos(double x, double *sine, double *cosine);

int main(void)
{
  double s = 7, c = 7;
  sincos(0.0, &s, &c);
  assert(c == 7);
}
