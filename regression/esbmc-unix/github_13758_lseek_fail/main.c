#include <assert.h>
#include <unistd.h>

int main(void)
{
  assert(lseek(0, -3, SEEK_CUR) >= 0);
}
