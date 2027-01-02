#include <math.h>

int main()
{
  float f = 1.0f;
  return cosf(f) > 0.0f && pow(f, 2.0) > 0.0 ? 0 : 1;
}
