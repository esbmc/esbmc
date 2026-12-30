#include <assert.h>
#include <sys/select.h>
#include <poll.h>
#include <unistd.h>

int main(void)
{
  struct pollfd p = {0, POLLIN, 0};
  int r = poll(&p, 1, 0);
  assert(r >= -1 && r <= 1);
  assert(p.events == POLLIN);
}
