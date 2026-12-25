#include <cassert>
#include <tuple>
int inc(int x)
{
  return x + 1;
}
int main()
{
  auto t = std::make_tuple(inc, 1);
  assert(std::get<0>(t)(std::get<1>(t)) == 1);
}
