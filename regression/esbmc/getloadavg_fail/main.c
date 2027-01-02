#define _GNU_SOURCE
#include <assert.h>
#include <stdlib.h>

int main(void)
{
  double load[3] = {-1, -1, -1};
  if (getloadavg(load, 3) == 3)
    assert(load[2] == -1);
}
