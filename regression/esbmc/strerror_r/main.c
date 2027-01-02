#include <assert.h>
#include <string.h>

int main(void)
{
  char text[16] = "";
  int error = strerror_r(2, text, sizeof(text));
  assert(error >= 0);
  assert(strlen(text) < sizeof(text));
  text[0] = 'x';
  strerror_r(2, text, 0);
  assert(text[0] == 'x');
}
