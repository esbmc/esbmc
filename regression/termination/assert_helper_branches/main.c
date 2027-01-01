// Branches the helper takes before it aborts do not keep the program running.
#include <stdio.h>
extern void abort(void);
int verbose;

void check(int cond)
{
  if (!cond)
  {
    if (verbose)
      printf("violated\n");
    abort();
  }
}

int main(void)
{
  int i = 0;
  while (1)
  {
    check(i < 5);
    i++;
  }
}
