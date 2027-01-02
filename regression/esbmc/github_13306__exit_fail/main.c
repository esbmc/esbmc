#include <stdlib.h>
#include <unistd.h>

int main(void)
{
  int *p = malloc(sizeof *p);
  _exit(0);
}
