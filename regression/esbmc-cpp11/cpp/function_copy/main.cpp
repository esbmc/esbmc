#include <cassert>
#include <functional>

int main()
{
  int k = 5;
  std::function<int(int)> f = [k](int x) { return x + k; };
  std::function<int(int)> g(f);
  f = [](int x) { return x; };
  assert(g(1) == 6 && f(1) == 1);

  g.swap(f);
  assert(f(1) == 6 && g(1) == 1);

  g = nullptr;
  assert(!g && g == nullptr && f != nullptr);
  f = g;
  assert(!f);
}
