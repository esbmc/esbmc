#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  std::string t("abc");

  std::string a;
  a.assign(t, 1, 2);
  assert(a == "bc" && a.length() == 2);
  a.assign(t, 1, std::string::npos);
  assert(a == "bc" && a.length() == 2);
  a.assign(t, 3, 1);
  assert(a.empty());

  std::string i("xy");
  i.insert(1, t, 1, 2);
  assert(i == "xbcy" && i.length() == 4);
  std::string j("xy");
  j.insert(1, t, 1, std::string::npos);
  assert(j == "xbcy" && j.length() == 4);
  j.insert(4, t, 3, 1);
  assert(j == "xbcy");

  std::string k("xy");
  k.insert(1, 3, 'c');
  assert(k == "xcccy" && k.length() == 5);
  k.insert(0, 0, 'c');
  assert(k == "xcccy");

  std::string self("abc");
  self.insert(1, self, 0, 3);
  assert(self == "aabcbc" && self.length() == 6);
  self.assign(self, 4, 2);
  assert(self == "bc");

  std::string nul("abcd");
  nul[1] = '\0';
  a.assign(nul, 0, 4);
  assert(a.length() == 4 && a[1] == '\0' && a[2] == 'c' && a[3] == 'd');

  a.assign(2, 'c');
  assert(a == "cc");
  a.assign(0, 'c');
  assert(a.empty());

  bool caught = false;
  try
  {
    a.assign(t, 4, 1);
  }
  catch (std::out_of_range &)
  {
    caught = true;
  }
  assert(caught);
  caught = false;
  try
  {
    j.insert(1, t, 4, 1);
  }
  catch (std::out_of_range &)
  {
    caught = true;
  }
  assert(caught && j == "xbcy");
}
