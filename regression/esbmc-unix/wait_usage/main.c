#define _DEFAULT_SOURCE
#include <assert.h>
#include <sys/types.h>
#include <sys/resource.h>
#include <sys/wait.h>

int main()
{
  int status;
  struct rusage usage;
  pid_t child = wait4(5, &status, 0, &usage);
  assert(child == 5 || child == -1);
  if (child == 5)
    assert(usage.ru_utime.tv_usec >= 0 && usage.ru_utime.tv_usec <= 999999);
  assert(wait3(0, 0, 0) != 0);

  siginfo_t info;
  int result = waitid(P_ALL, 0, &info, WEXITED);
  assert(result == 0 || result == -1);
  if (!result)
    assert(info.si_pid > 0);
}
