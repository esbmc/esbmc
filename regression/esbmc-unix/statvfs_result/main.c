#include <assert.h>
#include <errno.h>
#include <sys/statvfs.h>

int main()
{
  struct statvfs info;
  int result = statvfs("/", &info);
  assert(result == 0 || (result == -1 && errno > 0));
  result = fstatvfs(0, &info);
  assert(result == 0 || result == -1);
}
