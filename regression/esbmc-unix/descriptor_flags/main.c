#include <assert.h>
#include <sys/socket.h>

int pipe2(int pipefd[2], int flags);
int dup3(int fd, int copy, int flags);

int main()
{
  int pair[2];
  if (!pipe2(pair, 0))
    assert(pair[0] >= 0 && pair[1] >= 0 && pair[0] != pair[1]);
  assert(accept4(3, 0, 0, 0) >= -1);
  assert(dup3(4, 4, 0) == -1);
  int copy = dup3(4, 5, 0);
  assert(copy == 5 || copy == -1);
}
