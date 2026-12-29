#include <assert.h>
#include <sys/types.h>
#include <unistd.h>
#include <sys/select.h>

int main(void)
{
  // <sys/types.h> defines fd_set too on macOS
  fd_set s;
  FD_ZERO(&s);
  assert(!FD_ISSET(31, &s));
  FD_SET(31, &s);
  FD_SET(64, &s);
  assert(FD_ISSET(31, &s) && FD_ISSET(64, &s) && !FD_ISSET(63, &s));
  FD_CLR(31, &s);
  assert(!FD_ISSET(31, &s) && FD_ISSET(64, &s));
}
