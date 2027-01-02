#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <unistd.h>

void sincos(double x, double *sine, double *cosine);
void sincosf(float x, float *sine, float *cosine);

int main(void)
{
  double s, c;
  sincos(0.0, &s, &c);
  assert(s == 0 && c == 1);
  float sf, cf;
  sincosf(0.0f, &sf, &cf);
  assert(sf == 0 && cf == 1);

  int sign = 0;
  lgamma_r(5.0, &sign);
  assert(sign == 1);
  lgamma_r(-0.5, &sign);
  assert(sign == 1 || sign == -1);

  double load[2] = {-1, -1};
  int samples = getloadavg(load, 2);
  assert(samples <= 2);
  assert(samples < 1 || load[0] >= 0);
  assert(samples == 2 || load[1] == -1);
}
