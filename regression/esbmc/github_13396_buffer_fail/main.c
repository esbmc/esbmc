#include <string.h>

int nondet_int(void);

int main(void)
{
  char buf[64];
  strcpy(buf, strerror(nondet_int()));
  return 0;
}
