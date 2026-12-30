#include <vector>

int main()
{
  std::vector<int> v{1, 2};
  int &first = v.front();
  v.clear();
  v.push_back(3);
  return first;
}
