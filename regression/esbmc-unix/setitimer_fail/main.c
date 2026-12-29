#include <assert.h>
#include <sys/time.h>
int main(void)
{
  struct itimerval t = {{0, 0}, {1, 0}};
  // the time that is left is not known
  if (getitimer(ITIMER_REAL, &t) == 0)
    assert(t.it_value.tv_sec == 1);
}
