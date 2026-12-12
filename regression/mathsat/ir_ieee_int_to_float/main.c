/* Under --ir-ieee an int may exceed its width; equal values must still
 * convert to equal floats. */
#include <assert.h>

int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  int y = x;
  assert((float)x == (float)y);
  return 0;
}
