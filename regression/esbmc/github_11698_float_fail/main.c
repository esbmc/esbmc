#include <assert.h>
#include <stdio.h>
double nondet_double(void);
int main(void)
{
  char d[64] = "a";
  sprintf(d, "%f", nondet_double());
  assert(d[0] == 'a');
}
