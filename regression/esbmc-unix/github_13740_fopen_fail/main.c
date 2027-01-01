#include <assert.h>
#include <errno.h>
#include <stdio.h>

int main(void)
{
  errno = 0;
  FILE *file = fopen("/no/such/file", "r");
  if (!file)
    assert(errno == 0);
  return 0;
}
