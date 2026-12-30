#include <assert.h>
#include <stdlib.h>

int main(void)
{
  const char *text = " x";
  char *end;
  strtod(text, &end);
  assert(end != text);
}
