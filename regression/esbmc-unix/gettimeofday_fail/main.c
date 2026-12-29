#include <assert.h>
#include <sys/time.h>

int main(void)
{
  struct timeval tv = {0, 0};
  gettimeofday(&tv, NULL);
  // the call writes the time
  assert(tv.tv_sec == 0);
}
