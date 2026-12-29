#include <any>
#include <cassert>
#include <tuple>

int main()
{
  std::tuple<int, int> a(1, 2);
  std::tuple<int, std::any> b(a);
  assert(std::any_cast<int>(&std::get<1>(b)) == nullptr);
}
