#include <string_view>

int main()
{
  std::string_view sv("abc");
  return *sv.end();
}
