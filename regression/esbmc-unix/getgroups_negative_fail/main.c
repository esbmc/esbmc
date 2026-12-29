#include <assert.h>
#include <unistd.h>
int main(void)
{
  gid_t g[1];
  getgroups(-5, g);
  // reached
  assert(0);
}
