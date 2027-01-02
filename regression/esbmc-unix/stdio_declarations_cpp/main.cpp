#include <cassert>
#include <cstdio>
#include <cstdlib>

int main()
{
  char *text;
  int length = asprintf(&text, "%d", 42);
  if (length < 0)
    return 0;
  text[length] = 'x';
  assert(text[length] == 'x');
  std::free(text);
  return 0;
}
