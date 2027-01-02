#include <stack>
#include <vector>

int main()
{
  std::stack<int, std::vector<int>> s;
  s.push(1);
  s.pop();
  int x = s.top();
  (void)x;
  return 0;
}
