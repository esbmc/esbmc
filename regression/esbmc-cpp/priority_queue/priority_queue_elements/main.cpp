#include <cassert>
#include <queue>
#include <string>
#include <utility>
#include <vector>

struct Task
{
  int priority;
  std::string name;
};

struct Lower
{
  bool operator()(const Task &a, const Task &b) const
  {
    return a.priority < b.priority;
  }
};

int main()
{
  std::priority_queue<std::pair<int, int>> pairs;
  pairs.push(std::make_pair(1, 2));
  pairs.emplace(3, 1);
  assert(pairs.top().first == 3 && pairs.size() == 2);
  pairs.pop();
  assert(pairs.top().second == 2);

  std::priority_queue<Task, std::vector<Task>, Lower> tasks;
  tasks.push(Task{1, "a"});
  tasks.push(Task{2, "b"});
  assert(tasks.top().name == "b");

  std::priority_queue<int> x, y;
  x.push(1);
  std::swap(x, y);
  assert(x.empty() && y.top() == 1);
}
