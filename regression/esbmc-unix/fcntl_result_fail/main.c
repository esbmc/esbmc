#include <assert.h>
#include <fcntl.h>

int main()
{
  struct flock lock = {0};
  lock.l_type = F_WRLCK;
  if (fcntl(3, F_GETLK, &lock) != -1)
    assert(lock.l_type == F_WRLCK);
}
