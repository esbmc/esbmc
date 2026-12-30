#include <assert.h>
#include <unistd.h>
int main(void)
{
  char b[2] = {1, 2};
  if (pread(3, b, 2, 0) == 2)
    assert(b[0] == 1);
}
