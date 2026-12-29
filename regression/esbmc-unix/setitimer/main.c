#include <assert.h>
#include <errno.h>
#include <sys/time.h>
int main(void)
{
  struct itimerval t = {{0, 0}, {1, 500000}}, old;
  if (setitimer(ITIMER_REAL, &t, &old) == -1)
    assert(errno != 0);
  assert(t.it_value.tv_sec == 1);
  assert(getitimer(77, &old) == -1 && errno == EINVAL);

  struct timeval a = {1, 600000}, b = {0, 700000}, r;
  timeradd(&a, &b, &r);
  assert(r.tv_sec == 2 && r.tv_usec == 300000);
  timersub(&a, &b, &r);
  assert(r.tv_sec == 0 && r.tv_usec == 900000);
}
