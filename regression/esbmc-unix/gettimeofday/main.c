#include <assert.h>
// this defines struct timeval too
#include <sys/resource.h>
#include <sys/time.h>

int main(void)
{
  struct timeval tv;
  assert(gettimeofday(&tv, NULL) == 0);
  assert(tv.tv_usec >= 0 && tv.tv_usec < 1000000);
}
