#include <assert.h>
#include <stdlib.h>
#include <unistd.h>

int main(void)
{
  size_t page = getpagesize();
  char *b = malloc(16 + page);
  if (b)
    b[15] = 0;
  free(b);
  assert(getpagesize() == sysconf(_SC_PAGESIZE));
  return 0;
}
