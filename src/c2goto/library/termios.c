#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <termios.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

int tcgetattr(int fd, struct termios *settings)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct termios any;
  *settings = any;
  return 0;
}
#endif
