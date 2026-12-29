#include <assert.h>

struct a
{
  int x : 24;
  int y : 24;
};

int main(void)
{
  struct a v = {1, 2};
  unsigned char *p = (unsigned char *)&v;
  // y starts a new int, so it is in byte 4
  assert(p[3] == 2);
}
