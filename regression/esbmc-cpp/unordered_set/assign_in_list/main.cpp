#include <cassert>
#include <list>
#include <unordered_set>

// <list> keeps elements of an incomplete type in storage from malloc.
struct node
{
  std::list<node> children;
  std::unordered_set<int> s;
};

int main()
{
  node root, child;
  child.s.insert(1);
  root.children.push_back(child);
  auto it = root.children.front().s.begin();
  assert(*it == 1);
}
