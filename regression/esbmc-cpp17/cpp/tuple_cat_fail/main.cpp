#include <cassert>
#include <tuple>

int main()
{
  auto t = std::tuple_cat(std::make_tuple(1), std::make_tuple(2));
  assert(std::get<1>(t) == 1);
}
