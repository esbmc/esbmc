#include <assert.h>
#include <sys/times.h>
int main(void)
{
  struct tms t = {1, 1, 1, 1};
  if (times(&t) != (clock_t)-1)
    assert(t.tms_utime == 1);
}
