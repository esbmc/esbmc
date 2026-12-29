#include <stdio.h>
int main(void)
{
  FILE *f = popen("ls", "r");
  // no pclose
  return f != NULL;
}
