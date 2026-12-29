#include <assert.h>
#include <unistd.h>
#include <sys/types.h>

int main(void)
{
  fd_set s;
  FD_ZERO(&s);
  FD_SET(1, &s);
  // the call says which descriptors are ready
  if (select(2, &s, 0, 0, 0) == 1)
    assert(FD_ISSET(1, &s));
}
