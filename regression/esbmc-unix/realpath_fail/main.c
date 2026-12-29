#include <assert.h>
#include <stdlib.h>
char *realpath(const char *, char *);
int main(void)
{
  // the path may need more
  char b[8] = "x";
  if (realpath("a", b))
    assert(b[0] == '/');
}
