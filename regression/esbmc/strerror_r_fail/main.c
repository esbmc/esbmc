#include <assert.h>
#include <string.h>

int main(void)
{
  char text[16] = "";
  strerror_r(2, text, sizeof(text));
  assert(text[0] == 0);
}
