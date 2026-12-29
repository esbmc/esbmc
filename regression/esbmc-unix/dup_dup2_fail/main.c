#include <assert.h>
#include <unistd.h>
int main(void)
{
  // may fail
  assert(dup2(1, 7) == 7);
}
