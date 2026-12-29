#include <string_view>

int main()
{
  std::string_view sv("abcdef");
  std::string_view head = sv.substr(0, 2);
  return *head.end();
}
