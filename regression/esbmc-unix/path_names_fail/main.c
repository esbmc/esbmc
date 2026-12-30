#include <assert.h>
#include <libgen.h>

int main()
{
  char path[] = "/usr/lib";
  dirname(path);
  assert(path[4] == '/');
}
