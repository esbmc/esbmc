#include <assert.h>
#include <string.h>
#include <sys/stat.h>

int main(void)
{
  struct stat s;
  memset(&s, 0, sizeof s);
  // the call fills in the size
  if (fstat(0, &s) == 0 && lstat("file", &s) == 0 && stat(".", &s) == 0)
    assert(s.st_size == 0);
}
