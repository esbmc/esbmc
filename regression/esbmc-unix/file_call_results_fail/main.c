#include <assert.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

int main(void)
{
  int fd = openat(AT_FDCWD, "a", O_RDONLY);
  if (fd >= 0)
    assert(flock(fd, LOCK_EX) == 0);
  return 0;
}
