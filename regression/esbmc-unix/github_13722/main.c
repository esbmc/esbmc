#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

int main(void)
{
  int fd = open("file", O_RDWR);
  if (fd == -1)
  {
    assert(errno != 0);
    return 1;
  }
  assert(fd >= 0);
  char buffer[4];
  ssize_t got = read(fd, buffer, sizeof buffer);
  assert(got >= -1 && got <= 4);
  ssize_t put = write(fd, "abc", 3);
  assert(put >= -1 && put <= 3);
}
