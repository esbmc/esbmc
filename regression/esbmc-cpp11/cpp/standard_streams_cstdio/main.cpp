#include <cassert>
#include <cstdio>

int main()
{
  assert(stdin && stdout && stderr);
  assert(stdout != stderr);
  std::FILE *file = std::fopen("a", "r");
  assert(file != stdin);
  if (file)
    std::fclose(file);
  return 0;
}
