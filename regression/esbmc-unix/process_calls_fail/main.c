#include <assert.h>
#include <unistd.h>
int x;
int main(void)
{
  if (fork() == 0)
    x = 1;
  // not in the child
  assert(x == 0);
}
