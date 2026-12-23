#include <cassert>
#include <string>

int main()
{
  std::string s;
  s.assign("x", 1);
  assert(s.size() == 1 && s[0] == 'x');
  s.assign("abc", 3);
  assert(s.size() == 3 && s[0] == 'a' && s[2] == 'c');
  s.assign("abc", 0);
  assert(s.empty());

  std::string i("yz");
  i.insert(1, "abc", 3);
  assert(i.size() == 5 && i[0] == 'y' && i[3] == 'c' && i[4] == 'z');
  i.insert(0, "abc", 0);
  assert(i.size() == 5 && i[0] == 'y');
  return 0;
}
