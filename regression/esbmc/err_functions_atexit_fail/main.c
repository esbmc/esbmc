#include <assert.h>
#include <stdlib.h>

void err(int status, const char *format, ...) __attribute__((noreturn));

void handler(void)
{
  assert(0);
}

int main(void)
{
  atexit(handler);
  err(1, "stop");
}
