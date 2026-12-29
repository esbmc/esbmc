#include <assert.h>
#include <unistd.h>
int main(void)
{
  unsigned left = sleep(3);
  assert(left <= 3);
  int r = usleep(10);
  assert(r == 0 || r == -1);
}
