#include <assert.h>
#include <sys/resource.h>

int main(void)
{
  struct rlimit l = {0, 0};
  if (getrlimit(RLIMIT_NOFILE, &l) == 0)
    // the call writes the limits
    assert(l.rlim_max == 0);
}
