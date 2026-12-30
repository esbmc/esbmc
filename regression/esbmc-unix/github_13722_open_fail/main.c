#include <assert.h>
#include <fcntl.h>
#include <unistd.h>

int main(void)
{
  int fd = open("/no/such/file", O_RDONLY);
  assert(fd != -1);
}
