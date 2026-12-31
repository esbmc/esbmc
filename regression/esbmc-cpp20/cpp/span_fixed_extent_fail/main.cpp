#include <span>
#include <vector>

int main()
{
  std::vector<int> v{1, 2, 3};
  std::span<int, 2> s(v);
}
