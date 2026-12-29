#include <cassert>
#include <functional>

int main()
{
  std::function<int(int)> f = [](int x) { return x + 1; };
  std::function<int(int)> g = f;
  assert(g(1) == 3);
}
