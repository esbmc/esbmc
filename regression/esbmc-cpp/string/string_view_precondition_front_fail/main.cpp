#include <string_view>

int main()
{
  std::string_view sv("");
  char c = sv.front();
  (void)c;
  return 0;
}
