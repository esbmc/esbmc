#include <cassert>
#include <list>
#include <vector>

int main()
{
  const char data[3] = {'a', 'b', 'c'};
  const char *first = data, *last = data + 3;
  std::vector<char> v(1, 'z');
  std::vector<char>::iterator it = v.insert(v.end(), first, last);
  assert(it == v.begin() + 1 && *it == 'a');
  assert(v.size() == 4);
  assert(v[0] == 'z' && v[1] == 'a' && v[2] == 'b' && v[3] == 'c');

  std::list<int> l;
  l.push_back(1);
  l.push_back(2);
  std::vector<int> w(1, 3);
  w.insert(w.cbegin(), l.begin(), l.end());
  assert(w.size() == 3 && w[0] == 1 && w[1] == 2 && w[2] == 3);

  assert(w.insert(w.begin() + 1, l.end(), l.end()) == w.begin() + 1);
  assert(w.size() == 3);

  w.insert(w.begin(), 2, 0);
  assert(w.size() == 5 && w[0] == 0 && w[1] == 0 && w[2] == 1);

  std::vector<double> d(1, 0.5);
  d.insert(d.begin(), 2.0, 1.5);
  assert(d.size() == 3 && d[0] == 1.5 && d[1] == 1.5 && d[2] == 0.5);

  std::vector<int> x(1, 1);
  x.push_back(2);
  x.insert(x.begin() + 1, x.begin(), x.end());
  assert(x.size() == 4);
  assert(x[0] == 1 && x[1] == 1 && x[2] == 2 && x[3] == 2);
}
