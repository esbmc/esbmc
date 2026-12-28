#include <assert.h>
#include <limits.h>
#include <stdio.h>

int main(void)
{
  FILE *file = tmpfile();
  if (!file || fseek(file, 3000000000, SEEK_SET) != 0)
    return 0;
  assert(ftell(file) <= INT_MAX);
}
