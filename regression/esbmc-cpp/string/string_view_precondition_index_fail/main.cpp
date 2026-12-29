#include <string_view>

int main()
{
  std::string_view sv("abc");
  char c = sv[3];
  (void)c;
  return 0;
}
