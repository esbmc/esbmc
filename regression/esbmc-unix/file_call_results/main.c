#include <assert.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

int main(void)
{
  int fd = creat("a", 0600);
  assert(fd >= -1);
  if (fd == -1)
    return 1;
  int error = flock(fd, LOCK_EX);
  assert(error == 0 || error == -1);
  error = utimes("a", 0);
  assert(error == 0 || error == -1);
  int terminal = isatty(fd);
  assert(terminal == 0 || terminal == 1);
  mode_t old = umask(022);
  assert(old <= 0777);
  assert(umask(old) == 022 && umask(0) == old);
  return 0;
}
