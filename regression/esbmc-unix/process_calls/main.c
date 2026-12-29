#include <assert.h>
#include <unistd.h>
#include <errno.h>
int main(void)
{
  pid_t self = getpid();
  assert(self > 0 && getpid() == self);
  assert(getppid() >= 0);

  gid_t g[2];
  int n = getgroups(2, g);
  assert(n >= -1 && n <= 2);
  assert(getgroups(-5, g) == -1 && errno == EINVAL);

  pid_t child = fork();
  if (child == -1)
    assert(errno != 0 && getpid() == self);
  else if (child == 0)
  {
    char *args[] = {"a", NULL};
    assert(getpid() != self);
    assert(execv("a", args) == -1);
    _exit(1);
  }
  else
    assert(child != self && getpid() == self);
}
