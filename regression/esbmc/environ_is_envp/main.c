#include <assert.h>

extern char **environ;

int main(int argc, char **argv, char **envp)
{
  assert(envp == environ);
  return 0;
}
