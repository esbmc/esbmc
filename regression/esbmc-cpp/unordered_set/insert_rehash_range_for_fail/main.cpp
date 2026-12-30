#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c = {1, 2};
  for (int x : c)
    if (x < 3)
      c.insert(x + 2);
}
