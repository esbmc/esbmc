#include <assert.h>
#include <termios.h>

int main(void)
{
  struct termios t = {0};
  if (tcgetattr(0, &t) == 0)
    // the call writes the settings
    assert(t.c_lflag == 0);
}
