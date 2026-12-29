#include <assert.h>
#include <unistd.h>
int main(void)
{
  // may have no limit
  assert(sysconf(_SC_OPEN_MAX) > 0);
}
