#define _GNU_SOURCE
#include <string.h>

int main(void)
{
  char text[16] = "";
  const char *message = strerror_r(2, text, sizeof(text));
  __ESBMC_assert(message == text || text[0] == 0, "not written");
  __ESBMC_assert(message == text, "the text may be elsewhere");
}
