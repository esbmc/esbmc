#include <assert.h>
#include <unistd.h>
int main(void)
{
  // a signal may end it
  assert(sleep(3) == 0);
}
