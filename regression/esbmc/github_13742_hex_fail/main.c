#include <assert.h>
#include <stdlib.h>

int main(void)
{
  assert(strtod("0x10", NULL) == 0);
}
