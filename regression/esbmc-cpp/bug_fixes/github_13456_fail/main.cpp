#include <cassert>
#include <tuple>
int main()
{
  std::tuple t(1, 2L);
  assert(std::get<1>(t) == 3);
}
