#include <cassert>
#include <vector>

int main()
{
  std::vector<int> c = {1, 5};
  std::vector<int>::iterator it = c.insert(c.begin() + 1, {2, 3, 4});
  assert(*it == 2 && it == c.begin() + 1);
  assert(c.size() == 5);
  for (int i = 0; i < 5; i++)
    assert(c[i] == i + 1);

  it = c.insert(c.end(), {6});
  assert(*it == 6 && c.size() == 6);

  c.assign({7, 8});
  assert(c.size() == 2 && c[0] == 7 && c[1] == 8);
}
