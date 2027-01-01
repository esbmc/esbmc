#include <assert.h>
#include <stddef.h>
#include <sys/wait.h>

int main(void)
{
  int status = 0;
  if (waitpid(7, &status, 0) == 7)
    // the child may have failed
    assert(status == 0);
}
