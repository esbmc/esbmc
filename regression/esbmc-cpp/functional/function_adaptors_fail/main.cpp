#include <cassert>
#include <functional>

int main()
{
  assert(std::bind2nd(std::minus<int>(), 1)(3) == -2);
}
