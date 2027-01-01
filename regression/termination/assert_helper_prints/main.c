// What the helper does before it aborts does not keep the program running.
#include <stdio.h>
extern void abort(void);
int failed;

void check(int cond)
{
  if (!cond)
  {
    printf("violated\n");
    failed = 1;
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
