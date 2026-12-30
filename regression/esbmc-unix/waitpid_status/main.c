#include <assert.h>
#include <stddef.h>
#include <sys/wait.h>

int main(void)
{
  int status;
  pid_t p = wait(&status);
  assert(p == -1 || p > 0);
  // without WNOHANG, it does not return 0
  assert(waitpid(7, NULL, 0) != 0);
  p = waitpid(7, &status, WNOHANG);
  assert(p == -1 || p == 0 || p == 7);
}
