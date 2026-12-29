#include <cassert>
#include <tuple>

int main()
{
  std::tuple<int, int> t;
  assert(std::get<0>(t) == 0);
  assert(std::get<1>(t) != 0);
}
