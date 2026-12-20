#include <cassert>

int use(int v);

int main()
{
  assert(use(3) == 6);
  return 0;
}
