#include <assert.h>
#include <fcntl.h>

int main()
{
  assert(fcntl(3, F_GETFL) >= -1);
  assert(fcntl(-1, F_GETFD) == -1);
  int result = fcntl(3, F_SETFD, FD_CLOEXEC);
  assert(result == 0 || result == -1);
  result = fcntl(3, F_DUPFD, 10);
  assert(result >= 10 || result == -1);
}
