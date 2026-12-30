#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void)
{
  char text[16];
  assert(snprintf(text, sizeof text, "%f", INFINITY) != 3);
}
