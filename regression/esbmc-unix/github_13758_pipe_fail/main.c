#include <assert.h>
#include <unistd.h>

int main(void)
{
  int fds[2];
  assert(pipe(fds) == 0);
}
