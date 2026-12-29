#include <assert.h>
#include <termios.h>

int main(void)
{
  struct termios t;
  int r = tcgetattr(0, &t);
  assert(r == 0 || r == -1);
}
