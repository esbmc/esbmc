#include <assert.h>
#include <fcntl.h>
#include <unistd.h>

int main(void)
{
  char buffer[8];
  int directory = open("/", O_RDONLY);
  if (directory == -1)
    return 1;
  assert(read(directory, buffer, sizeof buffer) != -1);
}
