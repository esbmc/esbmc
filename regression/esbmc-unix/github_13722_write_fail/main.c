#include <assert.h>
#include <fcntl.h>
#include <unistd.h>

int main(void)
{
  int fd = open("/dev/full", O_WRONLY);
  if (fd == -1)
    return 1;
  assert(write(fd, "abc", 3) == 3);
}
