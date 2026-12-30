#include <assert.h>
#include <sys/resource.h>

int main(void)
{
  struct rusage u;
  if (getrusage(RUSAGE_SELF, &u) == 0)
    assert(u.ru_utime.tv_usec >= 0 && u.ru_utime.tv_usec < 1000000);
  struct rlimit l;
  int r = getrlimit(RLIMIT_NOFILE, &l);
  assert(r == 0 || r == -1);
}
