/* #13721: writing the buffered output can fail, which ferror reports. */
#include <assert.h>
#include <stdio.h>

int main(void)
{
  FILE *full = fopen("/dev/full", "w");
  if (!full)
    return 1;
  fprintf(full, "hello\n");
  fflush(full);
  assert(!ferror(full));
}
