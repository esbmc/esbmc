#include <stddef.h>
#include <cassert>

static int which(nullptr_t)
{
  return 1;
}
static int which(int *)
{
  return 2;
}

int main()
{
  int x = 0;
  assert(which(nullptr) == 1 && which(&x) == 2);
  return 0;
}
