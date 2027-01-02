// snprintf writes a member of a struct that also holds a pointer.
#include <stdio.h>

struct record
{
  char text[4];
  char *next;
};

int main(void)
{
  struct record r = {"0", 0};
  unsigned i = 0;
  while (1)
  {
    if (i == 10)
      snprintf(r.text, sizeof r.text, "%d", 7);
    if (i == 20)
      __ESBMC_assert(r.text[0] == '0', "the text is unchanged");
    i++;
  }
  return 0;
}
