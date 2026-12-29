#include <assert.h>
#include <poll.h>
#include <sys/select.h>

int main(void)
{
  struct pollfd p = {0, POLLIN, 0};
  // the call writes the events that occurred
  if (poll(&p, 1, 0) == 1)
    assert(p.revents == 0);
}
