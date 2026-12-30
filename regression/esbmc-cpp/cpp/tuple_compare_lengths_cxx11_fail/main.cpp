#include <tuple>

int main()
{
  std::tuple<int> a(1);
  std::tuple<int, int> b(1, 2);
  return a == b;
}
