#include <cassert>
#include <vector>

int main()
{
  const char data[3] = {'a', 'b', 'c'};
  const char *first = data, *last = data + 3;
  std::vector<char> v(1, 'z');
  v.insert(v.end(), first, last);
  assert(v[3] == 'b');
}
