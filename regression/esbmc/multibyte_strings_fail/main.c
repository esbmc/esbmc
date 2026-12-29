#include <stdlib.h>

int main(void)
{
  wchar_t w[2];
  // writes the terminating null character too
  mbstowcs(w, "ab", 3);
}
