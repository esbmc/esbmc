#include <string_view>

int main()
{
  std::string_view sv("");
  char c = sv.back();
  (void)c;
  return 0;
}
