#include <stdlib.h>
#include <unistd.h>

int main(void)
{
  // glibc and macOS allocate the buffer
  char *p = getcwd(NULL, 64);
  if (p)
    p[63] = 0;
  free(p);
  free(getcwd(NULL, 0));
}
