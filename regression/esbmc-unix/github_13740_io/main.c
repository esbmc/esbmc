#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

int main(void)
{
  errno = 0;
  FILE *file = fopen("/no/such/file", "r");
  if (!file)
  {
    assert(errno > 0);
    return 0;
  }

  errno = 0;
  if (fputs("x", file) == EOF)
    assert(errno > 0);

  errno = 0;
  if (fputc('x', file) == EOF)
    assert(errno > 0);

  errno = 0;
  if (fflush(file) == EOF)
    assert(errno > 0);

  errno = 0;
  if (fseek(file, 0, SEEK_SET) != 0)
    assert(errno > 0);

  errno = 0;
  if (fseeko(file, 0, SEEK_SET) != 0)
    assert(errno > 0);

  errno = 0;
  if (ftell(file) == -1)
    assert(errno > 0);

  errno = 0;
  if (fclose(file) != 0)
    assert(errno > 0);

  errno = 0;
  if (!fdopen(0, "r"))
    assert(errno > 0);

  char buffer[4];
  errno = 0;
  if (!fmemopen(buffer, sizeof buffer, "r"))
    assert(errno > 0);

  errno = 0;
  if (close(3) != 0)
    assert(errno > 0);

  errno = 0;
  assert(write(-1, buffer, 1) == -1 && errno == EBADF);

  errno = 0;
  assert(read(-1, buffer, 1) == -1 && errno == EBADF);

  errno = 0;
  if (close(-1) != 0)
    assert(errno == EBADF);

  errno = 0;
  assert(lseek(-1, 0, SEEK_SET) == -1 && errno == EBADF);
  return 0;
}
