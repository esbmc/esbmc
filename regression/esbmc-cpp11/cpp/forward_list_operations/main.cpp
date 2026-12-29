#include <cassert>
#include <forward_list>

int main()
{
  typedef std::forward_list<int> list;

  list f{3, 1, 2, 2};
  f.sort();
  assert(f == (list{1, 2, 2, 3}));
  f.unique();
  f.reverse();
  assert(f == (list{3, 2, 1}));
  f.remove_if([](int x) { return x == 2; });
  f.emplace_front(7);
  assert(f == (list{7, 3, 1}));

  list a{1, 4}, b{2, 3};
  a.merge(b);
  assert(b.empty() && a == (list{1, 2, 3, 4}));
  b.splice_after(b.before_begin(), a, a.begin());
  assert(b == (list{2}) && a == (list{1, 3, 4}));

  a.resize(1);
  a.insert_after(a.begin(), {5, 6});
  a.erase_after(a.begin(), a.end());
  assert(a == (list{1}) && a < b);
}
