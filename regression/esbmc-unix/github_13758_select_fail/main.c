#include <assert.h>
#include <stddef.h>
#include <sys/select.h>

int main(void)
{
  fd_set readable, writable;
  FD_ZERO(&readable);
  FD_ZERO(&writable);
  FD_SET(0, &readable);
  FD_SET(0, &writable);
  assert(select(1, &readable, &writable, NULL, NULL) <= 1);
}
