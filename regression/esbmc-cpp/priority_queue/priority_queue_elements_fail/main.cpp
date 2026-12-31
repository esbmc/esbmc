#include <cassert>
#include <queue>
#include <utility>

int main()
{
  std::priority_queue<std::pair<int, int>> q;
  q.push(std::make_pair(1, 2));
  q.push(std::make_pair(1, 3));
  assert(q.top().second == 2);
}
