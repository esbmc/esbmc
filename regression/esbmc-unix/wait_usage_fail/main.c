#define _DEFAULT_SOURCE
#include <assert.h>
#include <sys/types.h>
#include <sys/resource.h>
#include <sys/wait.h>

int main()
{
  int status = 0;
  if (wait4(5, &status, 0, 0) == 5)
    assert(status == 0);
}
