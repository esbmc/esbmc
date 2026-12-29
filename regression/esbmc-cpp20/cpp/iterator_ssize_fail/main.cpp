#include <cassert>
#include <iterator>
#include <vector>

int main()
{
  std::vector<int> v(3);
  assert(std::ssize(v) == 2);
}
