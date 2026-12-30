#include <cassert>
#include <any>
#include <string>

int main()
{
  std::any a = 3;
  bool caught = false;
  try
  {
    std::any_cast<double>(a);
  }
  catch (const std::bad_any_cast &)
  {
    caught = true;
  }
  assert(caught);

  std::string &s = a.emplace<std::string>("ab");
  s += "c";
  assert(std::any_cast<const std::string &>(a) == "abc");

  std::any b = std::make_any<int>(4);
  assert(std::any_cast<int>(b) == 4);
  std::any c(std::in_place_type<char>, 'x');
  assert(std::any_cast<char>(c) == 'x');
}
