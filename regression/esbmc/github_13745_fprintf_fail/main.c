#include <assert.h>
#include <stdio.h>

int main(void)
{
  FILE *input = fopen("/dev/null", "r");
  if (!input)
    return 0;
  assert(fprintf(input, "x") >= 0);
}
