#include <cassert>
#include <string>
#include <string_view>

int main()
{
  // A view need not end where its characters do.
  std::string_view word = "xlox", v = word.substr(1, 2);
  std::string a = "hello";
  assert(a.find(v) == 3 && a.rfind(v) == 3);
  assert(a.find_first_of(v) == 2 && a.find_last_not_of(v) == 1);
  assert(a.compare(v) < 0 && a.compare(3, 2, v) == 0);

  a = v;
  assert(a == "lo");
  a += v;
  a.append(v, 1);
  assert(a == "loloo");
  a.insert(1, v);
  assert(a == "llooloo");
  a.replace(0, a.size(), v);
  assert(a == "lo");
}
