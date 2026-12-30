#include <assert.h>

int pipe2(int pipefd[2], int flags);

int main()
{
  int pair[2] = {0, 0};
  if (!pipe2(pair, 0))
    assert(pair[0] == 0);
}
