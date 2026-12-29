#include <assert.h>
#include <unistd.h>
int main(void)
{
  // the file may not exist
  assert(unlink("a") == 0);
}
