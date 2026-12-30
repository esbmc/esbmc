#include <assert.h>
#include <errno.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

int main(void)
{
  fd_set readable, writable;
  FD_ZERO(&readable);
  FD_ZERO(&writable);
  int ready = select(1, &readable, &writable, NULL, NULL);
  assert(ready >= -1 && ready <= 2);
  int fds[2];
  if (pipe(fds) == 0)
    assert(fds[0] >= 0 && fds[1] >= 0);
  struct timespec time = {0, 1000};
  if (nanosleep(&time, NULL) == -1)
    assert(errno == EINTR);
}
