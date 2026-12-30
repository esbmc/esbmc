#include <assert.h>
#include <sys/stat.h>

int main(void)
{
  struct stat s;
  int r = stat("file", &s);
  assert(r == 0 || r == -1);
  assert(fstat(0, &s) >= -1);
}
