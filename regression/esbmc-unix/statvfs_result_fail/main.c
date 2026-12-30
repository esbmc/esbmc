#include <assert.h>
#include <sys/statvfs.h>

int main()
{
  struct statvfs info;
  info.f_bavail = 1;
  if (!statvfs("/", &info))
    assert(info.f_bavail == 1);
}
