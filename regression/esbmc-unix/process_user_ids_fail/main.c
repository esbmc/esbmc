#include <assert.h>
#include <unistd.h>

int main(void)
{
  // The result of setuid() is not checked.
  setuid(1000);
  assert(geteuid() != 0);
  return 0;
}
