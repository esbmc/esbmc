#include <assert.h>

void error(int status, int errnum, const char *format, ...);

int main(void)
{
  error(0, 0, "a zero status returns");
  assert(0);
}
