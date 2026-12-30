#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void)
{
  char text[16];
  assert(snprintf(text, sizeof text, "%f", INFINITY) == 3);
  assert(snprintf(text, sizeof text, "%F", -INFINITY) == 4);
  assert(snprintf(text, sizeof text, "%+.1f", INFINITY) == 4);
  assert(snprintf(text, sizeof text, "%05f", INFINITY) == 5);
  assert(snprintf(text, sizeof text, "%e", INFINITY) == 3);
  assert(snprintf(text, sizeof text, "%.2f", 1.5) == 4);
}
