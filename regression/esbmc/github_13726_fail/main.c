#include <assert.h>

int main(void)
{
  const char *text = "\xe9";
  assert(text[0] == 233);
  return 0;
}
