#include <assert.h>
#include <unistd.h>
int main(void)
{
  gid_t g[2] = {1, 1};
  if (getgroups(2, g) > 0)
    assert(g[0] == 1);
}
